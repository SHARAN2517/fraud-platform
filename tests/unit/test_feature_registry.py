"""Unit tests for the FeatureRegistry and metadata catalog."""

import json
from pathlib import Path
import pytest

from src.features.registry import FeatureMetadata, FeatureRegistry


def test_registry_registration_and_retrieval():
    """Verify feature registration and metadata fields."""
    reg = FeatureRegistry()
    meta = FeatureMetadata(
        name="txns_last_1h",
        description="Transactions in last 1 hour",
        dtype="int",
        family="velocity",
        entity_level="account",
        window="1h",
        source="transactions",
        source_columns=["transactions.timestamp"],
        formula="count(transactions in [T-1h, T))",
        nullable=False,
        version="1.0",
    )
    reg.register(meta)

    assert reg.has("txns_last_1h") is True
    retrieved = reg.get("txns_last_1h")
    assert retrieved is not None
    assert retrieved.name == "txns_last_1h"
    assert retrieved.family == "velocity"
    assert retrieved.source_columns == ["transactions.timestamp"]
    assert retrieved.version == "1.0"


def test_registry_save_and_json_serialization(tmp_path):
    """Verify registry exports clean, valid JSON."""
    reg = FeatureRegistry()
    reg.register(FeatureMetadata(
        name="f1", description="Test feature 1", dtype="float",
        family="transaction_context", entity_level="transaction",
        window="current", source="transactions", source_columns=["transactions.amount"],
    ))
    reg.register(FeatureMetadata(
        name="f2", description="Test feature 2", dtype="bool",
        family="device_intelligence", entity_level="device",
        window="current", source="devices", source_columns=["devices.is_emulator_flag"],
    ))

    out_file = tmp_path / "test_registry.json"
    reg.save_json(out_file)

    assert out_file.exists()
    with open(out_file, encoding="utf-8") as f:
        data = json.load(f)

    assert data["total_features"] == 2
    assert "f1" in data["features"]
    assert "f2" in data["features"]
    assert data["features"]["f1"]["source_columns"] == ["transactions.amount"]


def test_registry_validate_columns():
    """Verify registry flags missing and undocumented DataFrame columns."""
    reg = FeatureRegistry()
    reg.register(FeatureMetadata(name="feat_a", description="A", dtype="int", family="f", entity_level="e", window="w", source="s"))
    reg.register(FeatureMetadata(name="feat_b", description="B", dtype="int", family="f", entity_level="e", window="w", source="s"))

    # Case 1: Matching
    missing, extra = reg.validate_columns(["feat_a", "feat_b"])
    assert len(missing) == 0
    assert len(extra) == 0

    # Case 2: Missing feat_b, extra feat_c
    missing, extra = reg.validate_columns(["feat_a", "feat_c"])
    assert missing == ["feat_b"]
    assert extra == ["feat_c"]
