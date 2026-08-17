"""Integration tests for the complete Phase 5 Behavioral ML pipeline."""

from pathlib import Path
import pytest

from src.models.behavioral.config import Phase5Config
from src.models.behavioral.pipeline import Phase5BehavioralPipeline


def test_phase5_pipeline_execution():
    """Verify end-to-end Phase 5 pipeline executes and generates comparison dictionary."""
    config = Phase5Config(
        dataset_path="data/datasets/dev_1k",
        sequence_length=10,
        sequence_length_options=[5, 10],
    )
    config.lstm_autoencoder.epochs = 2
    config.anomaly.n_estimators = 20

    pipeline = Phase5BehavioralPipeline(config)
    results = pipeline.run(dataset_path="data/datasets/dev_1k", export=False)

    assert "comparison" in results
    assert "hard_negative_analysis" in results
    assert "camouflaged_fraud_analysis" in results
    assert "lead_time_report" in results
    assert "sequence_length_ablation" in results
    assert "drift_comparison" in results

    assert len(results["comparison"]) == 5
    assert len(results["sequence_length_ablation"]) == 2
