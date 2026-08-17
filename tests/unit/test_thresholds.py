"""Unit tests for threshold optimization."""

import numpy as np
import pytest

from src.models.threshold import ThresholdOptimizer


def test_threshold_optimizer_max_f1():
    """Verify F1 optimization finds the threshold with maximum F1."""
    y_val = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 0.1, 0.05, 0.01])

    optimizer = ThresholdOptimizer()
    res = optimizer.optimize_f1(y_val, y_score)

    assert res.strategy == "max_f1"
    # Perfect separation threshold should achieve F1 = 1.0 (threshold between 0.4 and 0.7)
    assert np.isclose(res.f1, 1.0)
    assert np.isclose(res.precision, 1.0)
    assert np.isclose(res.recall, 1.0)
    assert 0.41 <= res.optimal_threshold <= 0.70


def test_threshold_optimizer_min_cost():
    """Verify cost minimization selects appropriate conservative/aggressive threshold."""
    y_val = np.array([1, 1, 0, 0, 0])
    y_score = np.array([0.8, 0.4, 0.3, 0.2, 0.1])

    optimizer = ThresholdOptimizer()
    # High FN cost (100) vs low FP cost (1): should lower threshold to catch both frauds
    res_high_fn = optimizer.optimize_cost(y_val, y_score, fp_cost=1.0, fn_cost=100.0)
    assert res_high_fn.optimal_threshold <= 0.40
    assert res_high_fn.recall == 1.0
