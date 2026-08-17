"""Unit tests for Behavioral Isolation Forest and PyTorch LSTM Sequence Autoencoder."""

from pathlib import Path
import numpy as np
import pytest

from src.models.behavioral.anomaly import BehavioralIsolationForestModel
from src.models.behavioral.baseline import BehavioralBaselineEngine
from src.models.behavioral.config import LSTMAutoencoderConfig
from src.models.behavioral.lstm_autoencoder import LSTMSequenceAutoencoder
from src.models.behavioral.sequence_dataset import BehavioralSequenceLoader


@pytest.fixture(scope="module")
def dataset_artifacts():
    """Load prepared sequence dataset and baseline deviations for dev_1k."""
    loader = BehavioralSequenceLoader("data/datasets/dev_1k", sequence_length=10)
    seq_ds = loader.load_and_extract()
    base_engine = BehavioralBaselineEngine()
    train_dev = base_engine.extract_deviations_for_split("data/datasets/dev_1k", "train")
    val_dev = base_engine.extract_deviations_for_split("data/datasets/dev_1k", "validation")
    return seq_ds, train_dev, val_dev


def test_behavioral_isolation_forest_fit_predict_save_load(dataset_artifacts, tmp_path):
    """Verify Behavioral Isolation Forest fit, normalized scoring, and serialization."""
    _, train_dev, val_dev = dataset_artifacts
    model = BehavioralIsolationForestModel()
    model.fit(train_dev)

    scores = model.predict_score(val_dev)
    assert len(scores) == len(val_dev)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = BehavioralIsolationForestModel.load(out_dir)
    loaded_scores = loaded_model.predict_score(val_dev)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-5)


def test_lstm_sequence_autoencoder_fit_predict_save_load(dataset_artifacts, tmp_path):
    """Verify LSTM Sequence Autoencoder fit, reconstruction scoring, and serialization."""
    seq_ds, _, _ = dataset_artifacts
    config = LSTMAutoencoderConfig(epochs=2, batch_size=64, random_seed=42)
    model = LSTMSequenceAutoencoder(
        vocab_size=len(seq_ds.vocabulary),
        num_features=len(seq_ds.numerical_feature_names),
        config=config,
    )
    model.fit(seq_ds.train)

    scores = model.predict_score(seq_ds.val)
    assert len(scores) == len(seq_ds.val.transaction_ids)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = LSTMSequenceAutoencoder.load(out_dir)
    loaded_scores = loaded_model.predict_score(seq_ds.val)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-4)
