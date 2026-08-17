"""Unit tests for Multi-Signal probability calibration."""

from pathlib import Path
import numpy as np
import pytest

from src.fusion.calibration import ModalityScoreCalibrator, MultiSignalCalibrator


def test_modality_score_calibrator_fit_and_bounds():
    """Verify that score calibrator maps uncalibrated continuous scores to [0, 1]."""
    np.random.seed(42)
    raw = np.random.uniform(0.1, 0.9, size=100)
    y = (raw > 0.5).astype(int)

    cal = ModalityScoreCalibrator(method="isotonic")
    cal.fit(raw, y)

    preds = cal.transform(np.array([0.0, 0.2, 0.5, 0.8, 1.0]))
    assert np.all(preds >= 0.0)
    assert np.all(preds <= 1.0)
    assert preds[0] <= preds[-1]  # Monotonically non-decreasing


def test_multisignal_calibrator_save_and_load(tmp_path: Path):
    """Verify multi-signal calibrator serialization and reconstruction."""
    np.random.seed(42)
    X = np.random.uniform(0.0, 1.0, size=(100, 7))
    y = (X[:, 0] > 0.5).astype(int)

    cal = MultiSignalCalibrator(method="isotonic")
    cal.fit(X, y)

    save_dir = cal.save(tmp_path / "calibrators")
    loaded = MultiSignalCalibrator.load(save_dir)

    out_orig = cal.transform(X[:5])
    out_loaded = loaded.transform(X[:5])

    np.testing.assert_allclose(out_orig, out_loaded, rtol=1e-5)
