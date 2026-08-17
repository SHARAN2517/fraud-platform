"""Integration tests for the complete transaction modeling pipeline."""

from pathlib import Path
import numpy as np
import pytest

from src.models.config import ModelEvaluationConfig
from src.models.pipeline import TransactionModelingPipeline


def test_full_pipeline_run_and_structure():
    """Verify end-to-end training pipeline executes and produces expected comparison and ablation outputs."""
    config = ModelEvaluationConfig(
        random_seed=42,
        dataset_path="data/datasets/dev_1k",
    )
    config.xgboost.n_estimators = 20
    config.lightgbm.n_estimators = 20
    config.isolation_forest.n_estimators = 20

    pipeline = TransactionModelingPipeline(config)
    results = pipeline.run(dataset_path="data/datasets/dev_1k", export=False)

    assert "comparison" in results
    assert "model_summaries" in results
    assert "progressive_ablation" in results
    assert "leave_one_out_ablation" in results

    # 4 models + 1 random baseline
    assert len(results["comparison"]) == 5
    assert len(results["model_summaries"]) == 4
    assert len(results["progressive_ablation"]) == 7
    assert len(results["leave_one_out_ablation"]) == 5


def test_pipeline_reproducibility():
    """Verify identical random seeds produce identical test PR-AUC across pipeline runs."""
    config_1 = ModelEvaluationConfig(random_seed=42, dataset_path="data/datasets/dev_1k")
    config_1.xgboost.n_estimators = 20
    config_1.lightgbm.n_estimators = 20
    config_1.isolation_forest.n_estimators = 20

    pipeline_1 = TransactionModelingPipeline(config_1)
    results_1 = pipeline_1.run(dataset_path="data/datasets/dev_1k", export=False)

    pipeline_2 = TransactionModelingPipeline(config_1)
    results_2 = pipeline_2.run(dataset_path="data/datasets/dev_1k", export=False)

    xgb_1 = next(r for r in results_1["comparison"] if r["model"] == "xgboost")
    xgb_2 = next(r for r in results_2["comparison"] if r["model"] == "xgboost")

    assert np.isclose(xgb_1["pr_auc"], xgb_2["pr_auc"])
    assert np.isclose(xgb_1["recall"], xgb_2["recall"])
