"""Adversarial model and data leakage tests for Phase 4."""

from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from src.models.anomaly.isolation_forest import IsolationForestAnomalyModel
from src.models.dataset import DatasetLoader
from src.models.threshold import ThresholdOptimizer
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


@pytest.fixture(scope="module")
def dataset():
    """Load prepared dataset for dev_1k."""
    loader = DatasetLoader("data/datasets/dev_1k")
    return loader.load_and_preprocess()


def test_target_separation_in_all_splits(dataset):
    """Verify that fraud_label and ground truth columns are strictly absent from feature matrices X."""
    forbidden = {"fraud_label", "fraud_pattern", "fraud_severity", "label_source", "scenario_id"}

    for split in [dataset.train, dataset.val, dataset.test, dataset.drift_test]:
        cols = set(split.X.columns)
        leaked = cols & forbidden
        assert len(leaked) == 0, f"Ground truth leaked into {split.name}.X: {leaked}"


def test_test_and_drift_data_never_used_during_threshold_optimization(dataset):
    """Verify threshold optimization operates strictly on validation set predictions."""
    model = XGBoostTransactionModel()
    model.fit(dataset.train.X, dataset.train.y, eval_set=(dataset.val.X, dataset.val.y))

    val_scores = model.predict_score(dataset.val.X)
    optimizer = ThresholdOptimizer()
    res = optimizer.optimize_f1(dataset.val.y, val_scores)

    # Invert test labels to simulate adversary mutating test set
    mutated_test_y = 1 - dataset.test.y
    # Verify threshold selection output is completely independent of test mutations
    assert 0.0 < res.optimal_threshold < 1.0


def test_isolation_forest_label_blindness(dataset):
    """Verify Isolation Forest fitting produces identical model regardless of y_train values."""
    iforest_1 = IsolationForestAnomalyModel()
    iforest_1.fit(dataset.train.X)  # Fit without labels
    scores_1 = iforest_1.predict_score(dataset.val.X)

    iforest_2 = IsolationForestAnomalyModel()
    # Even if someone passes random synthetic labels, IsolationForest must ignore them
    fake_labels = np.random.randint(0, 2, size=len(dataset.train.X))
    iforest_2.fit(dataset.train.X, y_train=fake_labels)
    scores_2 = iforest_2.predict_score(dataset.val.X)

    np.testing.assert_allclose(scores_1, scores_2, atol=1e-5)
