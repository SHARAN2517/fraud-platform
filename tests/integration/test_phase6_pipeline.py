"""Integration test for Phase 6 Graph Intelligence Pipeline."""

import pytest

from src.graph.config import Phase6Config
from src.graph.pipeline import Phase6GraphPipeline


def test_phase6_pipeline_execution():
    """Verify end-to-end Phase 6 pipeline execution and report output."""
    config = Phase6Config(
        dataset_path="data/datasets/dev_1k",
    )
    config.anomaly.n_estimators = 20

    pipeline = Phase6GraphPipeline(config)
    results = pipeline.run(dataset_path="data/datasets/dev_1k", export=False)

    assert "comparison" in results
    assert "relational_fraud_patterns" in results
    assert "legitimate_sharing_fpr" in results
    assert "drift_comparison" in results
    assert len(results["comparison"]) >= 4
    assert len(results["relational_fraud_patterns"]) >= 3
