"""Unit tests for Phase 10 serving contracts and provenance manifest."""

import pytest
from src.serving.config import ServingConfig
from src.serving.manifest import ProvenanceManifestEngine
from src.serving.schemas import ScoreRequest, TransactionPayload


def test_provenance_manifest_deterministic_hash():
    """Verify that provenance manifest generates a reproducible SHA-256 hash."""
    engine1 = ProvenanceManifestEngine(ServingConfig())
    engine2 = ProvenanceManifestEngine(ServingConfig())

    m1 = engine1.get_manifest()
    m2 = engine2.get_manifest()

    assert len(m1.provenance_hash) == 64
    assert m1.provenance_hash == m2.provenance_hash
    assert m1.service_version == "1.0.0"
    assert m1.fusion_version == "v8.0-hierarchical-meta-stacker"


def test_score_request_validation():
    """Verify Pydantic request validation constraints."""
    # Valid request
    req = ScoreRequest(
        transaction=TransactionPayload(
            transaction_id="TXN-TEST-1",
            account_id="ACC-001",
            amount=49.99,
            timestamp="2025-01-01T12:00:00Z",
        )
    )
    assert req.transaction.amount == 49.99
    assert req.transaction.currency == "USD"

    # Invalid negative amount
    with pytest.raises(ValueError):
        ScoreRequest(
            transaction=TransactionPayload(
                transaction_id="TXN-INVALID",
                account_id="ACC-001",
                amount=-10.0,
                timestamp="2025-01-01T12:00:00Z",
            )
        )
