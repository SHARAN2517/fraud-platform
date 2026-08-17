"""Unit tests for Phase 4.1 Model Sanity and Separability Audit."""

import numpy as np
import pytest

from src.models.audit import ModelSanityAuditor
from src.models.dataset import DatasetLoader


@pytest.fixture(scope="module")
def dataset():
    """Load prepared dataset for dev_1k."""
    loader = DatasetLoader("data/datasets/dev_1k")
    return loader.load_and_preprocess()


def test_label_shuffle_test_detects_no_leakage(dataset):
    """Verify that label permutation collapses PR-AUC to random prevalence and ROC-AUC near 0.5."""
    auditor = ModelSanityAuditor()
    result = auditor.run_label_shuffle_test(dataset, num_seeds=3)

    assert result.leakage_detected is False
    # Shuffled PR-AUC should be close to test set prevalence (~0.1097)
    assert result.mean_pr_auc < 0.35
    # Shuffled ROC-AUC should be close to random 0.50
    assert 0.30 <= result.mean_roc_auc <= 0.70


def test_feature_separation_analysis(dataset):
    """Verify feature separation analysis computes valid class distributions."""
    auditor = ModelSanityAuditor()
    separations = auditor.analyze_feature_separations(dataset, top_k=5)

    assert len(separations) == 5
    for s in separations:
        assert s.feature_name in dataset.feature_names
        assert s.separation_magnitude >= 0.0


def test_score_distribution_analysis(dataset):
    """Verify prediction score distributions and margins are correctly computed."""
    auditor = ModelSanityAuditor()
    score_entries = auditor.analyze_score_distributions(dataset)

    assert len(score_entries) == 1
    entry = score_entries[0]
    assert entry.model_name == "xgboost"
    assert entry.legit_min <= entry.legit_median <= entry.legit_max
    assert entry.fraud_min <= entry.fraud_median <= entry.fraud_max
