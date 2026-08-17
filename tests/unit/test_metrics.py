"""Unit tests for the evaluation metrics framework."""

import numpy as np
import pytest

from src.models.config import CostScenario
from src.models.metrics import calculate_precision_at_k, compute_metrics


def test_metrics_calculation_known_values():
    """Verify precision, recall, f1, and confusion matrix on deterministic inputs."""
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.2, 0.1, 0.05])

    # With threshold = 0.5:
    # Preds = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0] (Indices 0, 1, 2, 3 positive)
    # TP: idx 0, 1 (2)
    # FP: idx 2, 3 (2)
    # FN: idx 4, 8 (2)
    # TN: idx 5, 6, 7, 9 (4)
    # Precision = 2/4 = 0.5, Recall = 2/4 = 0.5, F1 = 0.5

    report = compute_metrics(
        y_true=y_true,
        y_score=y_score,
        split_name="test",
        threshold=0.5,
        cost_scenarios=[CostScenario("Scenario_A", fp_cost=1.0, fn_cost=10.0, description="A")],
    )

    assert report.total_samples == 10
    assert report.fraud_samples == 4
    assert report.legitimate_samples == 6
    assert report.confusion.tp == 2
    assert report.confusion.fp == 2
    assert report.confusion.tn == 4
    assert report.confusion.fn == 2
    assert np.isclose(report.precision, 0.5)
    assert np.isclose(report.recall, 0.5)
    assert np.isclose(report.f1, 0.5)

    # Cost: FP*1 + FN*10 = 2*1 + 2*10 = 22.0
    assert len(report.cost_evaluations) == 1
    assert np.isclose(report.cost_evaluations[0].total_cost, 22.0)


def test_precision_at_k():
    """Verify Precision@K and Recall@K calculation."""
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.2, 0.1, 0.05])

    # Top 20% (K=2): top 2 predictions are indices 0, 1 (both fraud)
    # Precision@20% = 2/2 = 1.0, Recall@20% = 2/4 = 0.5
    cap = calculate_precision_at_k(y_true, y_score, k_ratio=0.20)
    assert cap.cutoff_rank == 2
    assert np.isclose(cap.precision, 1.0)
    assert np.isclose(cap.recall, 0.5)
    assert cap.fraud_captured == 2
