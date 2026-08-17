"""Integration tests for Phase 10 FastAPI serving endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.serving.api import app


def test_fastapi_health_endpoint():
    """Verify GET /health returns 200 and healthy service state."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "HEALTHY"
    assert "provenance_hash" in data


def test_fastapi_score_endpoint():
    """Verify POST /v1/risk/score evaluates transaction synchronously."""
    client = TestClient(app)
    payload = {
        "transaction": {
            "transaction_id": "TXN-TEST-100",
            "account_id": "ACC-0001",
            "amount": 75.00,
            "currency": "USD",
            "timestamp": "2025-03-09T12:00:00Z",
            "device_id": "DEV-001",
            "shipping_address_id": "ADDR-001",
            "is_emulator": False,
            "is_freight_forwarder": False,
        },
        "idempotency_key": "IDEMP-INTEG-1",
    }

    response = client.post("/v1/risk/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_id"] == "TXN-TEST-100"
    assert 0.0 <= data["risk_score"] <= 1000.0
    assert data["decision_action"] in ("ALLOW", "STEP_UP_2FA", "MANUAL_REVIEW", "DECLINE")
    assert data["signal_status"] in ("FULL", "PARTIAL_BEHAVIOR", "PARTIAL_GRAPH", "TRANSACTION_ONLY")
    assert "provenance_manifest" in data

    # Idempotent replay test
    replay_resp = client.post("/v1/risk/score", json=payload)
    assert replay_resp.status_code == 200
    replay_data = replay_resp.json()
    assert replay_data["is_idempotent_replay"] is True


def test_fastapi_metrics_endpoint():
    """Verify GET /metrics returns latency percentiles."""
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "requests_total" in data
    assert "latency_p50_ms" in data
