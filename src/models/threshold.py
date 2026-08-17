"""Validation-driven threshold optimization and business operating point selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


@dataclass
class ThresholdOptimizationResult:
    """Selected operating threshold and performance metrics on the optimization set."""
    strategy: str
    optimal_threshold: float
    precision: float
    recall: float
    f1: float
    expected_cost: Optional[float] = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ThresholdOptimizer:
    """Finds optimal decision thresholds strictly on the validation set."""

    def __init__(self, thresholds: np.ndarray | None = None) -> None:
        self.thresholds = thresholds if thresholds is not None else np.linspace(0.01, 0.99, 99)

    def optimize_f1(self, y_val: np.ndarray, y_score_val: np.ndarray) -> ThresholdOptimizationResult:
        """Find threshold that maximizes F1 score on validation predictions."""
        best_f1 = -1.0
        best_thresh = 0.5
        best_prec = 0.0
        best_rec = 0.0

        for thresh in self.thresholds:
            y_pred = (y_score_val >= thresh).astype(int)
            prec = float(precision_score(y_val, y_pred, zero_division=0))
            rec = float(recall_score(y_val, y_pred, zero_division=0))
            f1 = float(f1_score(y_val, y_pred, zero_division=0))

            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(thresh)
                best_prec = prec
                best_rec = rec

        return ThresholdOptimizationResult(
            strategy="max_f1",
            optimal_threshold=round(best_thresh, 4),
            precision=round(best_prec, 4),
            recall=round(best_rec, 4),
            f1=round(best_f1, 4),
            description="Threshold that maximizes harmonic mean of precision and recall on validation set",
        )

    def optimize_cost(
        self,
        y_val: np.ndarray,
        y_score_val: np.ndarray,
        fp_cost: float = 1.0,
        fn_cost: float = 10.0,
        scenario_name: str = "Scenario_A",
    ) -> ThresholdOptimizationResult:
        """Find threshold that minimizes total expected business cost on validation predictions."""
        min_cost = float("inf")
        best_thresh = 0.5
        best_prec = 0.0
        best_rec = 0.0
        best_f1 = 0.0

        for thresh in self.thresholds:
            y_pred = (y_score_val >= thresh).astype(int)
            fp = int(np.sum((y_val == 0) & (y_pred == 1)))
            fn = int(np.sum((y_val == 1) & (y_pred == 0)))
            cost = fp * fp_cost + fn * fn_cost

            if cost < min_cost:
                min_cost = cost
                best_thresh = float(thresh)
                best_prec = float(precision_score(y_val, y_pred, zero_division=0))
                best_rec = float(recall_score(y_val, y_pred, zero_division=0))
                best_f1 = float(f1_score(y_val, y_pred, zero_division=0))

        return ThresholdOptimizationResult(
            strategy=f"min_cost_{scenario_name}",
            optimal_threshold=round(best_thresh, 4),
            precision=round(best_prec, 4),
            recall=round(best_rec, 4),
            f1=round(best_f1, 4),
            expected_cost=round(float(min_cost), 2),
            description=f"Threshold that minimizes expected cost under FP_cost={fp_cost}, FN_cost={fn_cost}",
        )
