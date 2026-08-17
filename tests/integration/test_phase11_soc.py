"""Integration tests for Phase 11 SOC REST API endpoints."""

import pytest
from fastapi.testclient import TestClient
from src.soc.api import app


def _make_payload(txn_id: str = "TXN-API-1"):
    return {
        "transaction_id": txn_id,
        "account_id": "ACC-001",
        "amount": 400.0,
        "timestamp": "2025-01-01T12:00:00Z",
        "risk_score": 720.0,
        "decision_action": "MANUAL_REVIEW",
        "priority": "HIGH",
        "evidence_snapshot": {
            "transaction_id": txn_id,
            "account_id": "ACC-001",
            "timestamp": "2025-01-01T12:00:00Z",
            "amount": 400.0,
            "risk_score": 720.0,
            "decision_action": "MANUAL_REVIEW",
            "signal_status": "FULL",
            "reason_codes": ["RC-TXN-001"],
            "modality_probabilities": {"p4": 0.8},
            "provenance_hash": "prov-123",
            "dossier_hash": "dossier-123",
            "masked_card_token": "PT-***-1",
            "masked_ip": "10.0.***.***",
        },
    }


def test_fastapi_soc_case_lifecycle():
    """Verify complete SOC API workflow from creation to resolution and metrics."""
    client = TestClient(app)

    # 1. Create Case
    create_resp = client.post("/v1/soc/cases", json=_make_payload("TXN-API-100"))
    assert create_resp.status_code == 201
    case_data = create_resp.json()
    case_id = case_data["case_id"]
    assert case_data["status"] == "QUEUED"

    # 2. List Cases
    list_resp = client.get("/v1/soc/cases")
    assert list_resp.status_code == 200
    assert any(c["case_id"] == case_id for c in list_resp.json())

    # 3. Assign Case
    assign_resp = client.post(
        f"/v1/soc/cases/{case_id}/assign",
        json={"analyst_id": "analyst-42", "actor_id": "lead-01", "actor_role": "SOC_MANAGER"},
    )
    assert assign_resp.status_code == 200
    assert assign_resp.json()["status"] == "ASSIGNED"

    # 4. Workbench View
    wb_resp = client.get(f"/v1/soc/cases/{case_id}/workbench")
    assert wb_resp.status_code == 200
    wb_data = wb_resp.json()
    assert wb_data["audit_chain_valid"] is True
    assert "panel_a_decision" in wb_data

    # 5. Transition to Investigating
    trans_resp = client.post(
        f"/v1/soc/cases/{case_id}/transition",
        json={"target_state": "INVESTIGATING", "actor_id": "analyst-42", "actor_role": "ANALYST", "reason": "review"},
    )
    assert trans_resp.status_code == 200
    assert trans_resp.json()["status"] == "INVESTIGATING"

    # 6. Resolve Case
    resolve_resp = client.post(
        f"/v1/soc/cases/{case_id}/resolve",
        json={
            "resolution_state": "RESOLVED_CONFIRMED_FRAUD",
            "actor_id": "analyst-42",
            "actor_role": "ANALYST",
            "confidence": 0.95,
            "rationale": "Confirmed ATO pattern",
        },
    )
    assert resolve_resp.status_code == 200
    assert resolve_resp.json()["status"] == "RESOLVED_CONFIRMED_FRAUD"

    # 7. Get SOC Metrics
    metrics_resp = client.get("/v1/soc/metrics")
    assert metrics_resp.status_code == 200
    m_data = metrics_resp.json()
    assert m_data["resolved_cases_total"] >= 1
