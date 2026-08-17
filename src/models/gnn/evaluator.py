"""Comparative evaluation module for Phase 7 Heterogeneous GNN Subsystem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.metrics import ModelMetricsReport, compute_metrics


@dataclass
class GNNPatternRecallRecord:
    """Detection recall per fraud scenario across models."""
    pattern_name: str
    sample_count: int
    phase4_xgb_recall: float
    phase6_graph_if_recall: float
    classical_multimodal_recall: float
    graphsage_recall: float
    gat_recall: float
    gnn_multimodal_recall: float


@dataclass
class GNNLegitimateSharingFPR:
    """False positive rate on benign household/roommate sharing accounts."""
    total_shared_legitimate: int
    phase4_xgb_fpr: float
    phase6_graph_if_fpr: float
    classical_multimodal_fpr: float
    graphsage_fpr: float
    gat_fpr: float
    gnn_multimodal_fpr: float


class GNNEvaluator:
    """Evaluates 6-model ladder, relational pattern recall, and legitimate sharing FPR."""

    def evaluate_pattern_recalls(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p6_preds: np.ndarray,
        multi_preds: np.ndarray,
        sage_preds: np.ndarray,
        gat_preds: np.ndarray,
        gnn_multi_preds: np.ndarray,
        metadata: pd.DataFrame,
    ) -> List[GNNPatternRecallRecord]:
        """Compute pattern-level recall across all 6 models."""
        results: List[GNNPatternRecallRecord] = []
        if "fraud_pattern" not in metadata.columns:
            return results

        target_patterns = ["fraud_ring", "reseller_mule", "promo_abuse", "account_takeover", "synthetic_identity"]
        for pat in target_patterns:
            mask = (metadata["fraud_pattern"].astype(str) == pat).to_numpy()
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            r_p4 = float(np.sum(p4_preds[mask] == 1) / n_samples)
            r_p6 = float(np.sum(p6_preds[mask] == 1) / n_samples)
            r_multi = float(np.sum(multi_preds[mask] == 1) / n_samples)
            r_sage = float(np.sum(sage_preds[mask] == 1) / n_samples)
            r_gat = float(np.sum(gat_preds[mask] == 1) / n_samples)
            r_gnn_multi = float(np.sum(gnn_multi_preds[mask] == 1) / n_samples)

            results.append(GNNPatternRecallRecord(
                pattern_name=pat,
                sample_count=n_samples,
                phase4_xgb_recall=round(r_p4, 4),
                phase6_graph_if_recall=round(r_p6, 4),
                classical_multimodal_recall=round(r_multi, 4),
                graphsage_recall=round(r_sage, 4),
                gat_recall=round(r_gat, 4),
                gnn_multimodal_recall=round(r_gnn_multi, 4),
            ))

        return results

    def evaluate_legitimate_sharing_fpr(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p6_preds: np.ndarray,
        multi_preds: np.ndarray,
        sage_preds: np.ndarray,
        gat_preds: np.ndarray,
        gnn_multi_preds: np.ndarray,
        is_shared_legit_mask: np.ndarray,
    ) -> GNNLegitimateSharingFPR:
        """Compute false positive rate on legitimate accounts with benign entity sharing."""
        n_shared = int(np.sum(is_shared_legit_mask))
        if n_shared == 0:
            return GNNLegitimateSharingFPR(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        fp_p4 = int(np.sum(p4_preds[is_shared_legit_mask] == 1))
        fp_p6 = int(np.sum(p6_preds[is_shared_legit_mask] == 1))
        fp_multi = int(np.sum(multi_preds[is_shared_legit_mask] == 1))
        fp_sage = int(np.sum(sage_preds[is_shared_legit_mask] == 1))
        fp_gat = int(np.sum(gat_preds[is_shared_legit_mask] == 1))
        fp_gnn_multi = int(np.sum(gnn_multi_preds[is_shared_legit_mask] == 1))

        return GNNLegitimateSharingFPR(
            total_shared_legitimate=n_shared,
            phase4_xgb_fpr=round(float(fp_p4 / n_shared), 4),
            phase6_graph_if_fpr=round(float(fp_p6 / n_shared), 4),
            classical_multimodal_fpr=round(float(fp_multi / n_shared), 4),
            graphsage_fpr=round(float(fp_sage / n_shared), 4),
            gat_fpr=round(float(fp_gat / n_shared), 4),
            gnn_multimodal_fpr=round(float(fp_gnn_multi / n_shared), 4),
        )
