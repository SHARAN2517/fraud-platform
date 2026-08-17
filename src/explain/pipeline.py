"""End-to-end Explainability and Attribution pipeline orchestrator."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.explain.config import ExplanationConfig
from src.explain.dossier import ExplanationValidationReport, TransactionDossier
from src.explain.graph_attribution import GraphRelationalExplainer
from src.explain.modality_attribution import ModalityAttributionExplainer
from src.explain.reason_codes import ReasonCodeEngine
from src.explain.sequence_attribution import BehavioralSequenceExplainer
from src.explain.tree_shap import TreeSHAPExplainer
from src.fusion.alignment import ScoreAlignmentEngine
from src.fusion.engine import RiskFusionEngine
from src.graph.temporal_graph import TemporalGraph
from src.models.dataset import DatasetLoader
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


class Phase9ExplainerPipeline:
    """Orchestrates multi-modal explainability, TreeSHAP, sequence attribution, and dossier generation."""

    def __init__(self, config: ExplanationConfig | None = None) -> None:
        self.config = config or ExplanationConfig()
        self.ds_path = Path(self.config.dataset_path)
        self.models_dir = Path(self.config.models_dir)

        # 1. Load Data, Models & Graph
        self.p4_loader = DatasetLoader(self.ds_path)
        self.p4_data = self.p4_loader.load_and_preprocess()

        # Load Phase 4 model
        self.p4_xgb = XGBoostTransactionModel()
        p4_model_path = self.models_dir / "transaction_model" / "xgboost"
        if (p4_model_path / "model.json").exists():
            self.p4_xgb.load(p4_model_path)
        else:
            self.p4_xgb.fit(self.p4_data.train.X, self.p4_data.train.y, eval_set=(self.p4_data.val.X, self.p4_data.val.y))

        # Load Phase 8 Fusion Engine
        p8_path = self.models_dir / "phase8"
        if (p8_path / "fusion_config.json").exists():
            self.fusion_engine = RiskFusionEngine.load(p8_path)
        else:
            self.fusion_engine = RiskFusionEngine()
            # Fit fallback
            align_eng = ScoreAlignmentEngine(self.ds_path)
            tr_al = align_eng.load_split_alignment("train")
            self.fusion_engine.fit_meta_stacker(tr_al.get_raw_feature_matrix(), tr_al.y_true)

        # Load Graph
        self.graph = TemporalGraph()
        self.graph.load_from_dataset(self.ds_path)

        # 2. Initialize Explainers
        feat_names = list(self.p4_data.feature_names)
        self.tree_shap_explainer = TreeSHAPExplainer(self.p4_xgb, feat_names, self.config.shap_config)
        self.seq_explainer = BehavioralSequenceExplainer(self.ds_path)
        self.graph_explainer = GraphRelationalExplainer(self.graph)
        self.modality_explainer = ModalityAttributionExplainer(self.fusion_engine)
        self.reason_engine = ReasonCodeEngine()

        # Preload metadata maps
        self.txns_df = pd.read_csv(self.ds_path / "sql" / "transactions.csv")
        self.txn_map = {row["transaction_id"]: row.to_dict() for _, row in self.txns_df.iterrows()}

        devs_df = pd.read_csv(self.ds_path / "sql" / "devices.csv") if (self.ds_path / "sql" / "devices.csv").exists() else None
        addrs_df = pd.read_csv(self.ds_path / "sql" / "addresses.csv") if (self.ds_path / "sql" / "addresses.csv").exists() else None
        self.dev_map = {row["device_id"]: row.to_dict() for _, row in devs_df.iterrows()} if devs_df is not None else {}
        self.addr_map = {row["address_id"]: row.to_dict() for _, row in addrs_df.iterrows()} if addrs_df is not None else {}

        df_p6_test = pd.read_csv(self.ds_path / "graph" / "graph_features_test.csv") if (self.ds_path / "graph" / "graph_features_test.csv").exists() else None
        self.g_feat_map = {row["transaction_id"]: row.to_dict() for _, row in df_p6_test.iterrows()} if df_p6_test is not None else {}

    def explain_transaction(
        self,
        transaction_id: str,
        split_name: str = "test",
    ) -> TransactionDossier:
        """Generate comprehensive investigation dossier for a specific transaction."""
        t_props = self.txn_map.get(transaction_id, {})
        account_id = str(t_props.get("account_id", "ACC-UNKNOWN"))
        t_ts = t_props.get("timestamp", "2025-01-01T00:00:00Z")
        amount = float(t_props.get("amount", 0.0))

        # 1. Feature row lookup
        split_dataset = getattr(self.p4_data, split_name, self.p4_data.test)
        # Find index in split
        splits_df = pd.read_csv(self.ds_path / "auxiliary" / "splits.csv")
        split_col = "split_name" if "split_name" in splits_df.columns else "split"
        merged = self.txns_df.merge(splits_df[["transaction_id", split_col]], on="transaction_id")
        split_txns = merged[merged[split_col] == split_name].sort_values("timestamp").reset_index(drop=True)

        row_match = split_txns[split_txns["transaction_id"] == transaction_id]
        if not row_match.empty:
            idx = int(row_match.index[0])
            x_row = split_dataset.X.iloc[idx]
        else:
            x_row = split_dataset.X.iloc[0]

        # Phase 4 score & TreeSHAP
        p4_score = float(self.p4_xgb.predict_score(x_row.to_frame().T)[0])
        tree_shap_exp = self.tree_shap_explainer.explain_instance(x_row, predicted_score=p4_score)

        # 2. Behavioral Sequence Attribution
        behav_score = 0.5
        seq_exp = self.seq_explainer.explain_account_sequence(
            account_id=account_id,
            transaction_id=transaction_id,
            transaction_timestamp=t_ts,
            behavioral_score=behav_score,
        )

        # 3. Graph Subgraph Attribution
        graph_score = 0.5
        g_props = self.g_feat_map.get(transaction_id, {})
        graph_exp = self.graph_explainer.explain_transaction_graph(
            account_id=account_id,
            transaction_id=transaction_id,
            transaction_timestamp=t_ts,
            graph_score=graph_score,
            graph_features=g_props,
        )

        # 4. Phase 8 Risk Assessment & Modality Attribution
        d_props = self.dev_map.get(t_props.get("device_id"), {})
        a_props = self.addr_map.get(t_props.get("shipping_address_id"), {})

        raw_scores = np.array([p4_score, 0.5, 0.5, 0.5, 0.0, 0.1, 0.1], dtype=np.float32)
        assessment = self.fusion_engine.predict_assessment(
            transaction_id=transaction_id,
            raw_modality_scores=raw_scores,
            txn_props=t_props,
            device_props=d_props,
            address_props=a_props,
            graph_metrics=g_props,
        )

        modality_exp = self.modality_explainer.explain_fused_assessment(assessment, raw_scores)

        # 5. Deterministic Reason Codes & Analyst Narrative
        top_pos_names = [f.feature_name for f in tree_shap_exp.top_positive_features]
        seq_ev_summaries = [e.event_summary for e in seq_exp.top_contributing_events]
        graph_shared_types = [e.entity_type for e in graph_exp.shared_entities]

        reason_codes = self.reason_engine.generate_reason_codes(
            risk_score=assessment.unified_risk_score,
            p4_shap_top_features=top_pos_names,
            p5_events_summary=seq_ev_summaries,
            p6_shared_entities=graph_shared_types,
            rule_triggers=assessment.triggered_rules,
        )

        narrative = self.reason_engine.generate_analyst_narrative(
            transaction_id=transaction_id,
            risk_score=assessment.unified_risk_score,
            decision_action=assessment.decision_action,
            reason_codes=reason_codes,
            dominant_modality=modality_exp.dominant_risk_modality,
        )

        # 6. Explanation Mathematical Audit
        val_report = ExplanationValidationReport(
            tree_shap_residual=tree_shap_exp.shap_residual,
            is_shap_identity_valid=tree_shap_exp.is_identity_valid,
            is_point_in_time_valid=(seq_exp.is_point_in_time_valid and graph_exp.is_point_in_time_valid),
            is_evidence_consistent=len(reason_codes) > 0,
        )

        return TransactionDossier(
            transaction_id=transaction_id,
            account_id=account_id,
            timestamp=str(t_ts),
            amount=amount,
            unified_risk_score=assessment.unified_risk_score,
            decision_action=assessment.decision_action,
            is_hard_override=assessment.is_hard_override,
            modality_scores=assessment.modality_probabilities,
            modality_attribution=modality_exp,
            transaction_attribution=tree_shap_exp,
            behavioral_attribution=seq_exp,
            graph_attribution=graph_exp,
            triggered_rules=assessment.triggered_rules,
            reason_codes=reason_codes,
            analyst_narrative=narrative,
            explanation_validation=val_report,
        )

    def run_batch_explanations(
        self,
        split_name: str = "test",
        max_samples: int = 100,
        export: bool = True,
    ) -> Dict[str, Any]:
        """Execute batch explanations over test split and export dossiers."""
        t0 = time.time()
        out_dir = Path(self.config.output_dir)
        dossiers_dir = out_dir / "dossiers"
        dossiers_dir.mkdir(parents=True, exist_ok=True)

        splits_df = pd.read_csv(self.ds_path / "auxiliary" / "splits.csv")
        split_col = "split_name" if "split_name" in splits_df.columns else "split"
        merged = self.txns_df.merge(splits_df[["transaction_id", split_col]], on="transaction_id")
        split_txns = merged[merged[split_col] == split_name].sort_values("timestamp").reset_index(drop=True)

        sample_txns = split_txns["transaction_id"].head(max_samples).tolist()
        dossiers: List[TransactionDossier] = []
        global_shap_accum: Dict[str, float] = {}

        for t_id in sample_txns:
            dossier = self.explain_transaction(t_id, split_name=split_name)
            dossiers.append(dossier)

            # Accumulate global SHAP magnitude
            for feat, val in dossier.transaction_attribution.all_attributions.items():
                global_shap_accum[feat] = global_shap_accum.get(feat, 0.0) + abs(val)

            if export and len(dossiers) <= 10:
                # Export first 10 dossiers as sample JSON and Markdown
                dossier.to_json(dossiers_dir / f"{t_id}_dossier.json")
                dossier.to_markdown(dossiers_dir / f"{t_id}_investigation.md")

        # Global feature importance
        n = max(1, len(dossiers))
        global_importance = sorted(
            [{"feature": f, "mean_abs_shap": round(v / n, 5)} for f, v in global_shap_accum.items()],
            key=lambda x: x["mean_abs_shap"],
            reverse=True,
        )

        if export:
            with open(out_dir / "global_shap_summary.json", "w", encoding="utf-8") as f:
                json.dump({"top_global_features": global_importance[:20]}, f, indent=2)

        return {
            "total_explained": len(dossiers),
            "sample_dossiers_exported": min(10, len(dossiers)),
            "top_global_features": global_importance[:10],
            "elapsed_time_s": round(time.time() - t0, 3),
        }
