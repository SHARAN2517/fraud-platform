"""Comparative ablation and friction evaluation for Phase 8 Risk Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.fusion.router import DecisionRoutingBreakdown, DecisionRouter
from src.models.metrics import ModelMetricsReport, compute_metrics


@dataclass
class FusionPatternRecallRecord:
    """Detection recall per fraud scenario across standalone modalities and fusion."""
    pattern_name: str
    sample_count: int
    p4_xgb_recall: float
    p5_behav_recall: float
    p6_graph_recall: float
    p7_gnn_recall: float
    equal_weights_recall: float
    hierarchical_fusion_recall: float


@dataclass
class FusionLegitimateSharingFPR:
    """False positive rate on benign 91 household sharing accounts."""
    total_shared_legitimate: int
    p4_xgb_fpr: float
    p5_behav_fpr: float
    p6_graph_fpr: float
    p7_gnn_fpr: float
    equal_weights_fpr: float
    hierarchical_fusion_fpr: float


class FusionEvaluator:
    """Evaluates comparative ablation, pattern-level recall, and legitimate sharing safety."""

    def __init__(self, router: DecisionRouter | None = None) -> None:
        self.router = router or DecisionRouter()

    def evaluate_ablation_ladder(
        self,
        y_true: np.ndarray,
        p4_scores: np.ndarray,
        p5_scores: np.ndarray,
        p6_scores: np.ndarray,
        p7_scores: np.ndarray,
        eq_scores: np.ndarray,
        fused_scores: np.ndarray,
        thresholds: Dict[str, float] | None = None,
    ) -> List[Dict[str, Any]]:
        """Compute PR-AUC, ROC-AUC, Precision, Recall, F1 across comparative models with optimal & operational thresholds."""
        ths = thresholds or {}

        models_data = [
            ("Phase 4 XGBoost (Transaction Only)", p4_scores, ths.get("p4", 0.48)),
            ("Phase 5 Behavioral IF (Sequence Only)", p5_scores, ths.get("p5", 0.62)),
            ("Phase 6 Graph IF (Graph Only)", p6_scores, ths.get("p6", 0.72)),
            ("Phase 7 Hetero GraphSAGE (GNN Only)", p7_scores, ths.get("p7", 0.50)),
            ("Equal-Weights Average (P4+P5+P6+P7)", eq_scores, ths.get("eq", 0.25)),
            ("Hierarchical Risk Fusion Engine", fused_scores, ths.get("fused", 0.50)),
        ]

        rows = []
        for name, scores, th in models_data:
            rep = compute_metrics(y_true, scores, split_name="test", threshold=th)
            rows.append({
                "model": name,
                "pr_auc": rep.pr_auc,
                "roc_auc": rep.roc_auc,
                "precision": rep.precision,
                "recall": rep.recall,
                "f1": rep.f1,
                "threshold": th,
            })
        return rows

    def evaluate_pattern_recalls(
        self,
        y_true: np.ndarray,
        preds_p4: np.ndarray,
        preds_p5: np.ndarray,
        preds_p6: np.ndarray,
        preds_p7: np.ndarray,
        preds_eq: np.ndarray,
        preds_fused: np.ndarray,
        metadata: pd.DataFrame,
    ) -> List[FusionPatternRecallRecord]:
        """Compute fraud pattern recall across standalone modalities and fusion."""
        records: List[FusionPatternRecallRecord] = []
        if "fraud_pattern" not in metadata.columns:
            return records

        target_patterns = [
            "account_takeover",
            "reseller_mule",
            "promo_abuse",
            "fraud_ring",
            "synthetic_identity",
            "friendly_fraud",
            "velocity_burst",
        ]

        for pat in target_patterns:
            mask = (metadata["fraud_pattern"].astype(str) == pat).to_numpy()
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            r_p4 = float(np.sum(preds_p4[mask] == 1) / n_samples)
            r_p5 = float(np.sum(preds_p5[mask] == 1) / n_samples)
            r_p6 = float(np.sum(preds_p6[mask] == 1) / n_samples)
            r_p7 = float(np.sum(preds_p7[mask] == 1) / n_samples)
            r_eq = float(np.sum(preds_eq[mask] == 1) / n_samples)
            r_fused = float(np.sum(preds_fused[mask] == 1) / n_samples)

            records.append(FusionPatternRecallRecord(
                pattern_name=pat,
                sample_count=n_samples,
                p4_xgb_recall=round(r_p4, 4),
                p5_behav_recall=round(r_p5, 4),
                p6_graph_recall=round(r_p6, 4),
                p7_gnn_recall=round(r_p7, 4),
                equal_weights_recall=round(r_eq, 4),
                hierarchical_fusion_recall=round(r_fused, 4),
            ))

        return records

    def evaluate_legitimate_sharing_fpr(
        self,
        y_true: np.ndarray,
        preds_p4: np.ndarray,
        preds_p5: np.ndarray,
        preds_p6: np.ndarray,
        preds_p7: np.ndarray,
        preds_eq: np.ndarray,
        preds_fused: np.ndarray,
        is_shared_legit_mask: np.ndarray,
    ) -> FusionLegitimateSharingFPR:
        """Compute false positive rate on the 91 legitimate sharing accounts."""
        n_shared = int(np.sum(is_shared_legit_mask))
        if n_shared == 0:
            return FusionLegitimateSharingFPR(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        fp_p4 = int(np.sum(preds_p4[is_shared_legit_mask] == 1))
        fp_p5 = int(np.sum(preds_p5[is_shared_legit_mask] == 1))
        fp_p6 = int(np.sum(preds_p6[is_shared_legit_mask] == 1))
        fp_p7 = int(np.sum(preds_p7[is_shared_legit_mask] == 1))
        fp_eq = int(np.sum(preds_eq[is_shared_legit_mask] == 1))
        fp_fused = int(np.sum(preds_fused[is_shared_legit_mask] == 1))

        return FusionLegitimateSharingFPR(
            total_shared_legitimate=n_shared,
            p4_xgb_fpr=round(float(fp_p4 / n_shared), 4),
            p5_behav_fpr=round(float(fp_p5 / n_shared), 4),
            p6_graph_fpr=round(float(fp_p6 / n_shared), 4),
            p7_gnn_fpr=round(float(fp_p7 / n_shared), 4),
            equal_weights_fpr=round(float(fp_eq / n_shared), 4),
            hierarchical_fusion_fpr=round(float(fp_fused / n_shared), 4),
        )
