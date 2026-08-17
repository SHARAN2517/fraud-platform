"""Unit tests for probability calibration and reliability curves."""

import numpy as np
import pytest

from src.models.calibration import ProbabilityCalibrator


def test_calibration_fit_and_transform():
    """Verify Isotonic and Sigmoid calibration mapping on validation set."""
    y_val = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    # Uncalibrated raw scores (e.g. from tree model or anomaly score)
    y_score = np.array([0.1, 0.2, 0.25, 0.3, 0.45, 0.5, 0.7, 0.8, 0.85, 0.95])

    calibrator = ProbabilityCalibrator()
    calibrator, report = calibrator.evaluate_and_select(y_val, y_score, model_name="test_model")

    assert report.raw_brier_score >= 0.0
    assert report.selected_method in ("raw", "sigmoid", "isotonic")

    calibrated_probs = calibrator.calibrate(y_score)
    assert len(calibrated_probs) == len(y_score)
    assert np.all((calibrated_probs >= 0.0) & (calibrated_probs <= 1.0))
