"""Unit tests for the scientific research evaluation subsystem."""

import numpy as np
import pytest

from src.evaluation.benchmark_engine import ScientificBenchmarkEngine
from src.evaluation.config import EvaluationConfig
from src.evaluation.metrics import (
    compute_ece,
    compute_operational_cost,
    compute_wilson_binomial_interval,
    paired_bootstrap_difference_ci,
)


def test_compute_ece_perfect_and_imperfect():
    """Verify ECE calculation behavior."""
    # Perfect calibration
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    ece = compute_ece(y_true, y_prob, n_bins=5)
    assert ece == pytest.approx(0.0, abs=1e-5)

    # Poor calibration
    y_prob_bad = np.array([0.9, 0.9, 0.1, 0.1])
    ece_bad = compute_ece(y_true, y_prob_bad, n_bins=5)
    assert ece_bad > 0.5


def test_wilson_score_interval_bounds():
    """Verify Wilson binomial interval calculation."""
    # 0 / 91
    p_hat, low, high = compute_wilson_binomial_interval(0, 91, confidence=0.95)
    assert p_hat == 0.0
    assert low == 0.0
    assert 0.03 < high < 0.05

    # 12 / 12
    p_hat, low, high = compute_wilson_binomial_interval(12, 12, confidence=0.95)
    assert p_hat == 1.0
    assert 0.70 < low < 0.80
    assert high == 1.0


def test_paired_bootstrap_difference_ci():
    """Verify stratified paired bootstrap confidence interval calculation."""
    y = np.array([0]*50 + [1]*50)
    s_a = np.array([0.1]*50 + [0.9]*50)
    s_b = np.array([0.1]*50 + [0.9]*50)

    def dummy_acc(y_t, s):
        return float(np.mean((s >= 0.5) == y_t))

    res = paired_bootstrap_difference_ci(y, s_a, s_b, dummy_acc, n_resamples=100)
    assert res["delta_mean"] == pytest.approx(0.0, abs=1e-3)
    assert res["metric_a_mean"] == pytest.approx(1.0, abs=1e-3)
