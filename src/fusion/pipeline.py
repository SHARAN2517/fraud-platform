"""End-to-end Multi-Signal Risk Fusion pipeline orchestrator."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.fusion.alignment import ScoreAlignmentEngine
from src.fusion.calibration import MultiSignalCalibrator
from src.fusion.config import Phase8Config
from src.fusion.engine import FusedRiskAssessment, RiskFusionEngine
from src.fusion.evaluator import FusionEvaluator
from src.fusion.router import DecisionRouter
from src.models.dataset import DatasetLoader
from src.models.metrics import compute_metrics
from src.models.threshold import ThresholdOptimizer
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


class Phase8FusionPipeline:
    """Orchestrates multi-modal calibration, hierarchical fusion, ablation, and decision routing."""

    def __init__(self, config: Phase8Config | None = None) -> None:
        self.config = config or Phase8Config()
        self.alignment_engine = ScoreAlignmentEngine(self.config.dataset_path)
        self.calibrator = MultiSignalCalibrator(method=self.config.calibration_method)
        self.router = DecisionRouter(self.config.thresholds)
        self.engine = RiskFusionEngine(config=self.config, calibrator=self.calibrator)
        self.evaluator = FusionEvaluator(router=self.router)

    def run(
        self,
        dataset_path: str | Path | None = None,
        export: bool = True,
    ) -> Dict[str, Any]:
        """Execute full Multi-Signal Risk Fusion pipeline."""
        t0 = time.time()
        ds_path = Path(dataset_path or self.config.dataset_path)
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exp_dir = out_dir / "experiments"
        exp_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load Transaction Features and Models
        p4_loader = DatasetLoader(ds_path)
        p4_data = p4_loader.load_and_preprocess()

        p4_xgb = XGBoostTransactionModel()
        p4_xgb.fit(p4_data.train.X, p4_data.train.y, eval_set=(p4_data.val.X, p4_data.val.y))

        # Predict P4 scores across all splits
        p4_train_scores = p4_xgb.predict_score(p4_data.train.X)
        p4_val_scores = p4_xgb.predict_score(p4_data.val.X)
        p4_test_scores = p4_xgb.predict_score(p4_data.test.X)
        p4_drift_scores = p4_xgb.predict_score(p4_data.drift_test.X)

        # Load Phase 5, Phase 6 & Phase 7 scores
        behav_dir = ds_path / "behavioral"
        graph_dir = ds_path / "graph"
        gnn_dir = ds_path / "gnn"

        df_p5_test = pd.read_csv(behav_dir / "behavioral_scores_test.csv") if (behav_dir / "behavioral_scores_test.csv").exists() else None
        df_p6_test = pd.read_csv(graph_dir / "graph_scores_test.csv") if (graph_dir / "graph_scores_test.csv").exists() else None
        df_p7_test = pd.read_csv(gnn_dir / "gnn_scores_test.csv") if (gnn_dir / "gnn_scores_test.csv").exists() else None

        p5_test_if = dict(zip(df_p5_test["transaction_id"], df_p5_test["behavioral_iforest_score"])) if df_p5_test is not None and "behavioral_iforest_score" in df_p5_test.columns else None
        p5_test_lstm = dict(zip(df_p5_test["transaction_id"], df_p5_test["lstm_autoencoder_score"])) if df_p5_test is not None and "lstm_autoencoder_score" in df_p5_test.columns else None

        p6_test_if = dict(zip(df_p6_test["transaction_id"], df_p6_test["graph_isolation_forest_score"])) if df_p6_test is not None and "graph_isolation_forest_score" in df_p6_test.columns else None
        p6_test_comp = dict(zip(df_p6_test["transaction_id"], df_p6_test["composite_graph_anomaly_score"])) if df_p6_test is not None and "composite_graph_anomaly_score" in df_p6_test.columns else None

        p7_test_sage = dict(zip(df_p7_test["transaction_id"], df_p7_test["graphsage_score"])) if df_p7_test is not None and "graphsage_score" in df_p7_test.columns else None
        p7_test_gat = dict(zip(df_p7_test["transaction_id"], df_p7_test["gat_score"])) if df_p7_test is not None and "gat_score" in df_p7_test.columns else None

        # 2. Build Aligned Score Matrices for each split
        train_aligned = self.alignment_engine.load_split_alignment("train", p4_scores=p4_train_scores)
        val_aligned = self.alignment_engine.load_split_alignment("validation", p4_scores=p4_val_scores)
        test_aligned = self.alignment_engine.load_split_alignment(
            "test",
            p4_scores=p4_test_scores,
            p5_behav_scores=p5_test_if,
            p5_lstm_scores=p5_test_lstm,
            p6_graph_scores=p6_test_if,
            p6_comp_scores=p6_test_comp,
            p7_sage_scores=p7_test_sage,
            p7_gat_scores=p7_test_gat,
        )
        drift_aligned = self.alignment_engine.load_split_alignment("drift_test", p4_scores=p4_drift_scores)

        X_train_raw = train_aligned.get_raw_feature_matrix()
        X_val_raw = val_aligned.get_raw_feature_matrix()
        X_test_raw = test_aligned.get_raw_feature_matrix()
        X_drift_raw = drift_aligned.get_raw_feature_matrix()

        # 3. Fit Hierarchical Risk Fusion Engine on TRAIN & Validate on VAL
        self.engine.fit_meta_stacker(
            X_train_raw=X_train_raw,
            y_train=train_aligned.y_true,
            X_val_raw=X_val_raw,
            y_val=val_aligned.y_true,
        )

        # 4. Generate Predictions & Fused Risk Assessments
        # Load entity dictionaries for rule evaluation
        devs_df = pd.read_csv(ds_path / "sql" / "devices.csv") if (ds_path / "sql" / "devices.csv").exists() else None
        addrs_df = pd.read_csv(ds_path / "sql" / "addresses.csv") if (ds_path / "sql" / "addresses.csv").exists() else None
        txns_df = pd.read_csv(ds_path / "sql" / "transactions.csv")
        df_p6_test_feats = pd.read_csv(graph_dir / "graph_features_test.csv") if (graph_dir / "graph_features_test.csv").exists() else None

        dev_map = {row["device_id"]: row.to_dict() for _, row in devs_df.iterrows()} if devs_df is not None else {}
        addr_map = {row["address_id"]: row.to_dict() for _, row in addrs_df.iterrows()} if addrs_df is not None else {}
        txn_map = {row["transaction_id"]: row.to_dict() for _, row in txns_df.iterrows()}
        g_feat_map = {row["transaction_id"]: row.to_dict() for _, row in df_p6_test_feats.iterrows()} if df_p6_test_feats is not None else {}

        test_assessments: List[FusedRiskAssessment] = []
        for i, t_id in enumerate(test_aligned.transaction_ids):
            t_props = txn_map.get(t_id, {})
            d_props = dev_map.get(t_props.get("device_id"), {})
            a_props = addr_map.get(t_props.get("shipping_address_id"), {})
            g_props = g_feat_map.get(t_id, {})

            assessment = self.engine.predict_assessment(
                transaction_id=t_id,
                raw_modality_scores=X_test_raw[i],
                txn_props=t_props,
                device_props=d_props,
                address_props=a_props,
                graph_metrics=g_props,
            )
            test_assessments.append(assessment)

        # Vectorized scores for ablation
        fused_test_scores = np.array([a.calibrated_probability for a in test_assessments])
        fused_test_R = np.array([a.unified_risk_score for a in test_assessments])
        hard_actions = [a.decision_action if a.is_hard_override else None for a in test_assessments]

        # Equal-weights simple average across calibrated probabilities
        cal_test_matrix = self.calibrator.transform(X_test_raw)
        eq_test_scores = np.mean(cal_test_matrix, axis=1)

        # 5. Comparative Ablation Ladder Evaluation
        opt = ThresholdOptimizer()
        thresh_p4 = opt.optimize_f1(val_aligned.y_true, val_aligned.p4_xgb_scores).optimal_threshold
        thresh_fused = opt.optimize_f1(val_aligned.y_true, self.calibrator.transform(X_val_raw)[:, 0]).optimal_threshold
        val_cal_matrix = self.calibrator.transform(X_val_raw)
        thresh_eq = opt.optimize_f1(val_aligned.y_true, np.mean(val_cal_matrix, axis=1)).optimal_threshold

        ablation_ladder = self.evaluator.evaluate_ablation_ladder(
            y_true=test_aligned.y_true,
            p4_scores=test_aligned.p4_xgb_scores,
            p5_scores=test_aligned.p5_behav_if_scores,
            p6_scores=test_aligned.p6_graph_if_scores,
            p7_scores=test_aligned.p7_graphsage_scores,
            eq_scores=eq_test_scores,
            fused_scores=fused_test_scores,
            thresholds={
                "p4": thresh_p4,
                "p5": 0.62,
                "p6": 0.72,
                "p7": 0.50,
                "eq": thresh_eq,
                "fused": 0.50,
            },
        )

        # Incremental Fusion Modality Combinations
        inc_combinations = {}
        for combo_name, col_indices in [
            ("Fusion(P4)", [0]),
            ("Fusion(P4 + P5)", [0, 1, 2]),
            ("Fusion(P4 + P6)", [0, 3, 4]),
            ("Fusion(P4 + P7)", [0, 5, 6]),
            ("Fusion(P4 + P5 + P6)", [0, 1, 2, 3, 4]),
            ("Fusion(P4 + P5 + P6 + P7)", [0, 1, 2, 3, 4, 5, 6]),
        ]:
            cal_sub_train = X_train_raw[:, col_indices]
            cal_sub_val = X_val_raw[:, col_indices]
            cal_sub_test = X_test_raw[:, col_indices]

            from xgboost import XGBClassifier
            sub_stacker = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=self.config.random_seed)
            sub_stacker.fit(cal_sub_train, train_aligned.y_true, eval_set=[(cal_sub_val, val_aligned.y_true)], verbose=False)
            sub_val_scores = sub_stacker.predict_proba(cal_sub_val)[:, 1]
            sub_test_scores = sub_stacker.predict_proba(cal_sub_test)[:, 1]
            th_sub = opt.optimize_f1(val_aligned.y_true, sub_val_scores).optimal_threshold
            rep_sub = compute_metrics(test_aligned.y_true, sub_test_scores, split_name="test", threshold=th_sub)
            inc_combinations[combo_name] = {
                "pr_auc": rep_sub.pr_auc,
                "roc_auc": rep_sub.roc_auc,
                "precision": rep_sub.precision,
                "recall": rep_sub.recall,
                "f1": rep_sub.f1,
            }

        # 6. Pattern-Level Fraud Recall Breakdown
        p4_preds = (test_aligned.p4_xgb_scores >= thresh_p4).astype(int)
        p5_preds = (test_aligned.p5_behav_if_scores >= 0.62).astype(int)
        p6_preds = (test_aligned.p6_graph_if_scores >= 0.72).astype(int)
        p7_preds = (test_aligned.p7_graphsage_scores >= 0.50).astype(int)
        eq_preds = (eq_test_scores >= 0.50).astype(int)
        fused_preds = np.array([1 if a.decision_action != "ALLOW" else 0 for a in test_assessments])

        pattern_recalls = self.evaluator.evaluate_pattern_recalls(
            y_true=test_aligned.y_true,
            preds_p4=p4_preds,
            preds_p5=p5_preds,
            preds_p6=p6_preds,
            preds_p7=p7_preds,
            preds_eq=eq_preds,
            preds_fused=fused_preds,
            metadata=test_aligned.metadata,
        )

        # 7. Legitimate Entity-Sharing Safety Evaluation (91 accounts)
        is_shared_legit = np.zeros(len(test_aligned.y_true), dtype=bool)
        if df_p6_test_feats is not None:
            is_shared_legit = (
                (test_aligned.y_true == 0) &
                (
                    (df_p6_test_feats.get("graph_total_shared_entity_peers", 0) > 0) |
                    (df_p6_test_feats.get("graph_max_shared_device_accounts", 0) > 0)
                )
            ).to_numpy()

        legit_sharing_fpr = self.evaluator.evaluate_legitimate_sharing_fpr(
            y_true=test_aligned.y_true,
            preds_p4=p4_preds,
            preds_p5=p5_preds,
            preds_p6=p6_preds,
            preds_p7=p7_preds,
            preds_eq=eq_preds,
            preds_fused=fused_preds,
            is_shared_legit_mask=is_shared_legit,
        )

        # 8. Dynamic Friction Policy Routing Breakdown
        decision_breakdown = self.router.evaluate_routing_policy(
            risk_scores=fused_test_R,
            y_true=test_aligned.y_true,
            hard_actions=hard_actions,
        )

        # 9. Temporal Drift Evaluation
        drift_assessments: List[FusedRiskAssessment] = []
        for i, t_id in enumerate(drift_aligned.transaction_ids):
            t_props = txn_map.get(t_id, {})
            d_props = dev_map.get(t_props.get("device_id"), {})
            a_props = addr_map.get(t_props.get("shipping_address_id"), {})

            assessment = self.engine.predict_assessment(
                transaction_id=t_id,
                raw_modality_scores=X_drift_raw[i],
                txn_props=t_props,
                device_props=d_props,
                address_props=a_props,
            )
            drift_assessments.append(assessment)

        fused_drift_scores = np.array([a.calibrated_probability for a in drift_assessments])
        rep_fused_test = compute_metrics(test_aligned.y_true, fused_test_scores, split_name="test", threshold=0.50)
        rep_fused_drift = compute_metrics(drift_aligned.y_true, fused_drift_scores, split_name="drift_test", threshold=0.50)

        # 10. Serialization and Output Artifact Export
        if export:
            self.engine.save(out_dir)

            fusion_data_dir = ds_path / "fusion"
            fusion_data_dir.mkdir(parents=True, exist_ok=True)

            df_fused_test = pd.DataFrame([
                {
                    "transaction_id": a.transaction_id,
                    "y_true": test_aligned.y_true[i],
                    "unified_risk_score": a.unified_risk_score,
                    "calibrated_probability": a.calibrated_probability,
                    "decision_action": a.decision_action,
                    "is_hard_override": a.is_hard_override,
                    "reason_codes": ",".join(a.reason_codes),
                    "triggered_rules": ",".join(a.triggered_rules),
                    **{f"prob_{k}": v for k, v in a.modality_probabilities.items()},
                }
                for i, a in enumerate(test_assessments)
            ])
            df_fused_test.to_csv(fusion_data_dir / "fused_scores_test.csv", index=False)

            with open(exp_dir / "fusion_model_comparison.json", "w", encoding="utf-8") as f:
                json.dump({
                    "ablation_ladder": ablation_ladder,
                    "incremental_combinations": inc_combinations,
                    "pattern_recalls": [asdict(r) for r in pattern_recalls],
                    "legitimate_sharing_fpr": asdict(legit_sharing_fpr),
                    "decision_breakdown": asdict(decision_breakdown),
                    "drift_comparison": {
                        "test_pr_auc": rep_fused_test.pr_auc,
                        "drift_pr_auc": rep_fused_drift.pr_auc,
                        "delta_pr_auc": round(rep_fused_drift.pr_auc - rep_fused_test.pr_auc, 4),
                    },
                }, f, indent=2)

        return {
            "ablation_ladder": ablation_ladder,
            "pattern_recalls": pattern_recalls,
            "legitimate_sharing_fpr": legit_sharing_fpr,
            "decision_breakdown": decision_breakdown,
            "elapsed_time_s": round(time.time() - t0, 3),
        }
