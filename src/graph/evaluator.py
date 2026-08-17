"""Comparative evaluation module for Phase 6 Graph Intelligence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.metrics import ModelMetricsReport, compute_metrics


@dataclass
class RelationalFraudPatternRecall:
    """Detection recall on specific coordinated and graph-sharing fraud patterns."""
    pattern_name: str
    sample_count: int
    phase4_xgb_recall: float
    phase5_behavioral_recall: float
    phase6_graph_if_recall: float
    phase6_composite_graph_recall: float


@dataclass
class LegitimateSharingFPREvaluation:
    """False positive rate on legitimate accounts with benign device/address sharing."""
    total_shared_legitimate: int
    flagged_by_phase4_xgb: int
    fpr_phase4_xgb: float
    flagged_by_phase5_behavioral: int
    fpr_phase5_behavioral: float
    flagged_by_phase6_graph: int
    fpr_phase6_graph: float


class GraphEvaluator:
    """Evaluates graph-based anomaly scores and comparative synergy against Phase 4 and Phase 5."""

    def evaluate_relational_patterns(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p5_preds: np.ndarray,
        p6_if_preds: np.ndarray,
        p6_comp_preds: np.ndarray,
        metadata: pd.DataFrame,
    ) -> List[RelationalFraudPatternRecall]:
        """Evaluate recall across coordinated entity-sharing fraud scenarios."""
        results: List[RelationalFraudPatternRecall] = []
        if "fraud_pattern" not in metadata.columns:
            return results

        target_patterns = ["fraud_ring", "reseller_mule", "promo_abuse", "account_takeover", "synthetic_identity"]
        for pat in target_patterns:
            mask = (metadata["fraud_pattern"].astype(str) == pat).to_numpy()
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            r_p4 = float(np.sum(p4_preds[mask] == 1) / n_samples)
            r_p5 = float(np.sum(p5_preds[mask] == 1) / n_samples)
            r_p6_if = float(np.sum(p6_if_preds[mask] == 1) / n_samples)
            r_p6_comp = float(np.sum(p6_comp_preds[mask] == 1) / n_samples)

            results.append(RelationalFraudPatternRecall(
                pattern_name=pat,
                sample_count=n_samples,
                phase4_xgb_recall=round(r_p4, 4),
                phase5_behavioral_recall=round(r_p5, 4),
                phase6_graph_if_recall=round(r_p6_if, 4),
                phase6_composite_graph_recall=round(r_p6_comp, 4),
            ))

        return results

    def evaluate_legitimate_sharing_fpr(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p5_preds: np.ndarray,
        p6_preds: np.ndarray,
        df_graph_features: pd.DataFrame,
    ) -> LegitimateSharingFPREvaluation:
        """Evaluate false positive rate on legitimate accounts that share devices or addresses."""
        legit_mask = (y_true == 0)
        # Legitimate accounts that have shared device or address peers
        shared_mask = (
            (df_graph_features.get("graph_total_shared_entity_peers", 0) > 0)
            | (df_graph_features.get("graph_max_shared_device_accounts", 0) > 0)
            | (df_graph_features.get("graph_max_shared_address_accounts", 0) > 0)
        ).to_numpy()

        target_mask = legit_mask & shared_mask
        n_shared_legit = int(np.sum(target_mask))

        if n_shared_legit == 0:
            return LegitimateSharingFPREvaluation(0, 0, 0.0, 0, 0.0, 0, 0.0)

        fp_p4 = int(np.sum(p4_preds[target_mask] == 1))
        fp_p5 = int(np.sum(p5_preds[target_mask] == 1))
        fp_p6 = int(np.sum(p6_preds[target_mask] == 1))

        return LegitimateSharingFPREvaluation(
            total_shared_legitimate=n_shared_legit,
            flagged_by_phase4_xgb=fp_p4,
            fpr_phase4_xgb=round(float(fp_p4 / n_shared_legit), 4),
            flagged_by_phase5_behavioral=fp_p5,
            fpr_phase5_behavioral=round(float(fp_p5 / n_shared_legit), 4),
            flagged_by_phase6_graph=fp_p6,
            fpr_phase6_graph=round(float(fp_p6 / n_shared_legit), 4),
        )
