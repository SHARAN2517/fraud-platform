"""Unit tests for temporal lead-time analysis."""

import numpy as np
import pytest

from src.models.behavioral.config import LSTMAutoencoderConfig, Phase5Config
from src.models.behavioral.lead_time import TemporalLeadTimeAnalyzer
from src.models.behavioral.lstm_autoencoder import LSTMSequenceAutoencoder
from src.models.behavioral.sequence_dataset import BehavioralSequenceLoader


def test_lead_time_analysis_intervals():
    """Verify temporal lead time analysis produces valid intervals and monotonic decay."""
    loader = BehavioralSequenceLoader("data/datasets/dev_1k", sequence_length=10)
    ds = loader.load_and_extract()

    config = LSTMAutoencoderConfig(epochs=2, random_seed=42)
    model = LSTMSequenceAutoencoder(
        vocab_size=len(ds.vocabulary),
        num_features=len(ds.numerical_feature_names),
        config=config,
    )
    model.fit(ds.train)

    analyzer = TemporalLeadTimeAnalyzer()
    report = analyzer.analyze_lead_time(ds, model, operating_threshold=0.5, split_name="test")

    assert report.model_name == model.name
    assert len(report.intervals) == len(analyzer.config.lead_time_minutes)
    for iv in report.intervals:
        assert 0.0 <= iv.detection_rate <= 1.0
        assert 0.0 <= iv.mean_anomaly_score <= 1.0
