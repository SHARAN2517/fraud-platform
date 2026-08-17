"""Unit tests for point-in-time behavioral baseline calculations."""

import numpy as np
import pytest

from src.models.behavioral.baseline import BehavioralBaselineEngine


def test_baseline_extraction_values_and_columns():
    """Verify baseline engine extracts expected deviation features with valid ranges."""
    engine = BehavioralBaselineEngine()
    df_dev = engine.extract_deviations_for_split("data/datasets/dev_1k", "validation")

    assert len(df_dev) == 638  # Validation split row count
    for f in engine.feature_names:
        assert f in df_dev.columns
        assert not df_dev[f].isna().any()

    # Composite deviation score must be strictly in [0, 1]
    scores = df_dev["composite_behavioral_deviation_score"].to_numpy()
    assert np.all((scores >= 0.0) & (scores <= 1.0))
