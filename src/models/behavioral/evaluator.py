"""Comprehensive comparative evaluator for Phase 5 behavioral ML models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.models.metrics import ModelMetricsReport, compute_metrics


@dataclass
class HardNegativeEvaluationResult:
    """False positive rate and behavior on benign/legitimate anomalous transactions."""
    total_hard_negatives: int
    flagged_by_phase4_xgb: int
    fpr_phase4_xgb: float
    flagged_by_phase5_behavioral: int
    fpr_phase5_behavioral: float
    flagged_by_combined: int
    fpr_combined: float


@dataclass
class CamouflagedFraudEvaluationResult:
    """Detection recall on organic browsing and camouflaged fraud scenarios."""
    pattern_name: str
    total_samples: int
    recall_phase4_xgb: float
    recall_phase5_behavioral: float
    recall_combined: float


@dataclass
class BehavioralModelComparisonSummary:
    """Standardized summary comparing Phase 4 vs Phase 5 vs Combined model."""
    models_table: list[dict[str, Any]]
    hard_negative_analysis: HardNegativeEvaluationResult
    camouflaged_fraud_analysis: list[CamouflagedFraudEvaluationResult]
    drift_comparison: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_table": self.models_table,
            "hard_negative_analysis": asdict(self.hard_negative_analysis),
            "camouflaged_fraud_analysis": [asdict(c) for c in self.camouflaged_fraud_analysis],
            "drift_comparison": self.drift_comparison,
        }


class BehavioralEvaluator:
    """Evaluates standalone and fused behavioral models across standard splits and specialized subsets."""

    def evaluate_hard_negatives(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p5_preds: np.ndarray,
        comb_preds: np.ndarray,
        metadata: pd.DataFrame,
    ) -> HardNegativeEvaluationResult:
        """Measure false positive behavior on legitimate transactions with high amounts or novel devices."""
        # Define hard negatives as legitimate transactions with amount > 90th percentile of legit amounts
        legit_mask = (y_true == 0)
        amounts = metadata["amount"].to_numpy(dtype=float) if "amount" in metadata.columns else np.zeros_like(y_true)
        
        if np.sum(legit_mask) > 0:
            p90 = float(np.percentile(amounts[legit_mask], 90))
            hard_neg_mask = legit_mask & (amounts >= p90)
        else:
            hard_neg_mask = legit_mask

        n_hn = int(np.sum(hard_neg_mask))
        if n_hn == 0:
            return HardNegativeEvaluationResult(0, 0, 0.0, 0, 0.0, 0, 0.0)

        fp_p4 = int(np.sum(p4_preds[hard_neg_mask] == 1))
        fp_p5 = int(np.sum(p5_preds[hard_neg_mask] == 1))
        fp_comb = int(np.sum(comb_preds[hard_neg_mask] == 1))

        return HardNegativeEvaluationResult(
            total_hard_negatives=n_hn,
            flagged_by_phase4_xgb=fp_p4,
            fpr_phase4_xgb=round(float(fp_p4 / n_hn), 4),
            flagged_by_phase5_behavioral=fp_p5,
            fpr_phase5_behavioral=round(float(fp_p5 / n_hn), 4),
            flagged_by_combined=fp_comb,
            fpr_combined=round(float(fp_comb / n_hn), 4),
        )

    def evaluate_camouflaged_fraud(
        self,
        y_true: np.ndarray,
        p4_preds: np.ndarray,
        p5_preds: np.ndarray,
        comb_preds: np.ndarray,
        metadata: pd.DataFrame,
    ) -> list[CamouflagedFraudEvaluationResult]:
        """Evaluate detection recall on organic shopping fraud patterns (friendly fraud, reseller mule, promo abuse)."""
        results: list[CamouflagedFraudEvaluationResult] = []
        if "fraud_pattern" not in metadata.columns:
            return results

        target_patterns = ["friendly_fraud", "reseller_mule", "promo_abuse", "account_takeover"]
        for pat in target_patterns:
            mask = (metadata["fraud_pattern"].astype(str) == pat).to_numpy()
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            r_p4 = float(np.sum(p4_preds[mask] == 1) / n_samples)
            r_p5 = float(np.sum(p5_preds[mask] == 1) / n_samples)
            r_comb = float(np.sum(comb_preds[mask] == 1) / n_samples)

            results.append(CamouflagedFraudEvaluationResult(
                pattern_name=pat,
                total_samples=n_samples,
                recall_phase4_xgb=round(r_p4, 4),
                recall_phase5_behavioral=round(r_p5, 4),
                recall_combined=round(r_comb, 4),
            ))

        return results
