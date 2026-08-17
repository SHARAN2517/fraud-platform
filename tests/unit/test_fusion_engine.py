"""Unit tests for RiskFusionEngine and serialization."""

from pathlib import Path
import numpy as np
import pytest

from src.fusion.calibration import MultiSignalCalibrator
from src.fusion.config import Phase8Config
from src.fusion.engine import RiskFusionEngine


def test_fusion_engine_fit_predict_and_bounds(tmp_path: Path):
    """Verify that RiskFusionEngine fits meta-stacker and outputs calibrated scores in [0, 1000]."""
    np.random.seed(42)
    X = np.random.uniform(0.0, 1.0, size=(100, 7))
    y = (X[:, 0] > 0.5).astype(int)

    engine = RiskFusionEngine()
    engine.fit_meta_stacker(X, y)

    assessment = engine.predict_assessment(
        transaction_id="TXN-TEST-1",
        raw_modality_scores=X[0],
        txn_props={"amount": 50.0},
    )

    assert 0.0 <= assessment.unified_risk_score <= 1000.0
    assert 0.0 <= assessment.calibrated_probability <= 1.0
    assert assessment.decision_action in ("ALLOW", "STEP_UP_2FA", "MANUAL_REVIEW", "DECLINE")

    # Test Save & Load
    save_dir = engine.save(tmp_path / "fusion_engine")
    loaded_engine = RiskFusionEngine.load(save_dir)

    loaded_assessment = loaded_engine.predict_assessment(
        transaction_id="TXN-TEST-1",
        raw_modality_scores=X[0],
        txn_props={"amount": 50.0},
    )

    assert loaded_assessment.unified_risk_score == assessment.unified_risk_score
    assert loaded_assessment.decision_action == assessment.decision_action
