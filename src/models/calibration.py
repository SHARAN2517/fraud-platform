"""Probability calibration and reliability curve analysis.

Provides:
- Brier score calculation
- Reliability curve (calibration curve) binning
- Isotonic and Sigmoid (Platt Scaling) calibrators fitted strictly on VALIDATION predictions
- Comparative calibration selector
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


@dataclass
class CalibrationReport:
    """Evaluation metrics comparing raw vs calibrated probabilities."""
    model_name: str
    raw_brier_score: float
    sigmoid_brier_score: float
    isotonic_brier_score: float
    selected_method: str
    prob_true_raw: list[float]
    prob_pred_raw: list[float]
    prob_true_calibrated: list[float]
    prob_pred_calibrated: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProbabilityCalibrator:
    """Fits and applies probability calibration methods using validation set predictions."""

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self.isotonic: Optional[IsotonicRegression] = None
        self.sigmoid: Optional[LogisticRegression] = None
        self.is_fitted = False

    def fit(self, y_val: np.ndarray, y_score_val: np.ndarray) -> ProbabilityCalibrator:
        """Fit calibration mapping on validation set predictions."""
        # 1. Fit Isotonic Regression
        self.isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.isotonic.fit(y_score_val, y_val)

        # 2. Fit Sigmoid (Platt Scaling via logistic regression on logit or score)
        self.sigmoid = LogisticRegression(C=1.0, solver="lbfgs")
        self.sigmoid.fit(y_score_val.reshape(-1, 1), y_val)

        self.is_fitted = True
        return self

    def calibrate(self, y_score: np.ndarray, method: str | None = None) -> np.ndarray:
        """Apply fitted calibration to raw scores."""
        if not self.is_fitted:
            raise ValueError("Calibrator is not fitted!")

        m = method or self.method
        if m == "isotonic" and self.isotonic is not None:
            return np.clip(self.isotonic.predict(y_score), 0.0, 1.0)
        elif m == "sigmoid" and self.sigmoid is not None:
            return self.sigmoid.predict_proba(y_score.reshape(-1, 1))[:, 1]
        else:
            return y_score

    def evaluate_and_select(
        self,
        y_val: np.ndarray,
        y_score_val: np.ndarray,
        model_name: str = "model",
    ) -> tuple[ProbabilityCalibrator, CalibrationReport]:
        """Fit, evaluate on validation set, and select best calibration method."""
        self.fit(y_val, y_score_val)

        raw_brier = float(brier_score_loss(y_val, y_score_val))
        
        cal_sig = self.calibrate(y_score_val, method="sigmoid")
        sig_brier = float(brier_score_loss(y_val, cal_sig))

        cal_iso = self.calibrate(y_score_val, method="isotonic")
        iso_brier = float(brier_score_loss(y_val, cal_iso))

        # Select method with lowest validation Brier score
        best_method = "raw"
        best_brier = raw_brier

        if sig_brier < best_brier:
            best_brier = sig_brier
            best_method = "sigmoid"

        if iso_brier < best_brier:
            best_brier = iso_brier
            best_method = "isotonic"

        self.method = best_method

        # Compute calibration curves for raw and chosen calibrated
        n_bins = 5
        prob_true_raw, prob_pred_raw = calibration_curve(y_val, y_score_val, n_bins=n_bins, strategy="uniform")
        best_cal_scores = self.calibrate(y_score_val, method=best_method)
        prob_true_cal, prob_pred_cal = calibration_curve(y_val, best_cal_scores, n_bins=n_bins, strategy="uniform")

        report = CalibrationReport(
            model_name=model_name,
            raw_brier_score=round(raw_brier, 4),
            sigmoid_brier_score=round(sig_brier, 4),
            isotonic_brier_score=round(iso_brier, 4),
            selected_method=best_method,
            prob_true_raw=[round(float(v), 4) for v in prob_true_raw],
            prob_pred_raw=[round(float(v), 4) for v in prob_pred_raw],
            prob_true_calibrated=[round(float(v), 4) for v in prob_true_cal],
            prob_pred_calibrated=[round(float(v), 4) for v in prob_pred_cal],
        )

        return self, report
