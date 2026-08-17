"""Unit tests for point-in-time behavioral sequence extraction."""

import numpy as np
import pytest

from src.models.behavioral.sequence_dataset import BehavioralSequenceLoader


@pytest.fixture(scope="module")
def seq_dataset():
    """Load prepared sequence dataset for dev_1k."""
    loader = BehavioralSequenceLoader("data/datasets/dev_1k", sequence_length=15)
    return loader.load_and_extract()


def test_sequence_lengths_and_matrix_shapes(seq_dataset):
    """Verify extracted batch matrices match specified sequence lengths."""
    for batch in [seq_dataset.train, seq_dataset.val, seq_dataset.test, seq_dataset.drift_test]:
        n_samples = len(batch.transaction_ids)
        assert batch.event_ids_matrix.shape == (n_samples, 15)
        assert batch.numerical_features_matrix.shape == (n_samples, 15, len(seq_dataset.numerical_feature_names))
        assert len(batch.y) == n_samples
        assert np.all(batch.sequence_lengths <= 15)
        assert np.all(batch.sequence_lengths >= 0)


def test_left_padding_token_zero(seq_dataset):
    """Verify left padding uses token ID 0 (<PAD>) for short sequences."""
    test_batch = seq_dataset.test
    for i, act_len in enumerate(test_batch.sequence_lengths):
        pad_len = 15 - act_len
        if pad_len > 0:
            assert np.all(test_batch.event_ids_matrix[i, :pad_len] == seq_dataset.vocabulary.pad_id)
