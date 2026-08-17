"""Tests for src.common.schemas — Pydantic event and response models."""

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from src.common.schemas import (
    EventEnvelope,
    EventType,
    HealthResponse,
    LabelSource,
    NetworkInfo,
    NetworkType,
    RiskCategory,
    RiskScoreBreakdown,
    RiskScoreResponse,
    TransactionPayload,
)


# ---------------------------------------------------------------------------
# EventEnvelope
# ---------------------------------------------------------------------------

def _make_event(**overrides) -> dict:
    """Build a valid event dict with optional overrides."""
    base = {
        "event_id": "evt-001",
        "event_type": "transaction",
        "timestamp": "2025-01-15T10:30:00Z",
        "account_id": "acc-001",
        "device_id": "dev-001",
        "network": {
            "ip_risk_score": 0.2,
            "network_type": "residential",
        },
        "transaction": {
            "transaction_id": "txn-001",
            "amount": "49.99",
            "currency": "USD",
            "merchant_id": "merch-001",
            "payment_token_id": "tok-001",
        },
    }
    base.update(overrides)
    return base


def test_valid_transaction_event():
    """A fully populated transaction event should parse without error."""
    event = EventEnvelope(**_make_event())
    assert event.event_type == EventType.TRANSACTION
    assert event.schema_version == "1.0"
    assert event.transaction is not None
    assert event.transaction.amount == Decimal("49.99")


def test_event_rejects_unsupported_schema_version():
    """Events with unknown schema versions should be rejected."""
    with pytest.raises(ValueError, match="Unsupported schema version"):
        EventEnvelope(**_make_event(schema_version="2.0"))


def test_network_info_validates_ip_risk_score_range():
    """ip_risk_score must be in [0, 1]."""
    with pytest.raises(ValueError):
        NetworkInfo(ip_risk_score=1.5, network_type="residential")


def test_event_without_transaction_payload():
    """Login events should parse even without a transaction payload."""
    data = _make_event(event_type="login")
    del data["transaction"]
    event = EventEnvelope(**data)
    assert event.event_type == EventType.LOGIN
    assert event.transaction is None


# ---------------------------------------------------------------------------
# RiskScoreResponse
# ---------------------------------------------------------------------------

def test_risk_score_response():
    """RiskScoreResponse should accept valid score data."""
    resp = RiskScoreResponse(
        transaction_id="txn-001",
        fused_score=75.5,
        risk_category=RiskCategory.HIGH,
        breakdown=RiskScoreBreakdown(
            ml_score=80.0,
            behavioral_score=60.0,
            graph_score=70.0,
            rule_score=90.0,
        ),
        explanation=["High ML score", "Shared device with flagged account"],
        model_version="v0.1.0",
        computed_at=datetime.now(timezone.utc),
    )
    assert resp.fused_score == 75.5
    assert len(resp.explanation) == 2


def test_risk_score_rejects_out_of_range():
    """Fused score must be in [0, 100]."""
    with pytest.raises(ValueError):
        RiskScoreResponse(
            transaction_id="txn-001",
            fused_score=150.0,
            risk_category=RiskCategory.CRITICAL,
            breakdown=RiskScoreBreakdown(),
            model_version="v0.1.0",
            computed_at=datetime.now(timezone.utc),
        )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

def test_label_source_values():
    """LabelSource enum must match SQL label_source_type values."""
    expected = {"analyst", "chargeback", "synthetic_seed", "rule_auto", "model_auto"}
    actual = {ls.value for ls in LabelSource}
    assert actual == expected


def test_risk_category_values():
    """RiskCategory must have exactly four levels."""
    assert len(RiskCategory) == 4
    assert set(RiskCategory) == {
        RiskCategory.LOW,
        RiskCategory.MEDIUM,
        RiskCategory.HIGH,
        RiskCategory.CRITICAL,
    }


# ---------------------------------------------------------------------------
# HealthResponse
# ---------------------------------------------------------------------------

def test_health_response_defaults():
    """HealthResponse should have sensible defaults."""
    h = HealthResponse(version="0.1.0", api_version="v1")
    assert h.status == "ok"
