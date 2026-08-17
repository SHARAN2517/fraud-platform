"""Unit tests for event vocabulary tokenizer and serialization."""

from pathlib import Path
import pytest

from src.models.behavioral.vocabulary import EventVocabulary


def test_vocabulary_encoding_and_unk_handling(tmp_path):
    """Verify vocabulary encoding, unknown token fallback, and JSON serialization."""
    vocab = EventVocabulary()
    train_events = ["login", "search", "product_view", "add_to_cart", "transaction"]
    vocab.fit(train_events)

    assert vocab.encode("login") == vocab.token_to_id["login"]
    assert vocab.encode("search") == vocab.token_to_id["search"]
    # Unknown event must map cleanly to unk_id (1)
    assert vocab.encode("exotic_unknown_event") == vocab.unk_id

    # Serialization
    out_file = tmp_path / "vocab.json"
    vocab.save(out_file)
    loaded_vocab = EventVocabulary.load(out_file)

    assert loaded_vocab.encode("login") == vocab.encode("login")
    assert loaded_vocab.encode("random_string") == loaded_vocab.unk_id
