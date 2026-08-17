"""Integration tests for Staging Shadow Mode deployment, live traffic streaming, and report generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest
from fastapi.testclient import TestClient

from src.serving.api import app
from src.serving.shadow import ShadowModeManager
from src.serving.shadow_monitor import ShadowTelemetryMonitor
from src.serving.shadow_traffic_stream import ObfuscatedTrafficStreamSimulator


@pytest.fixture
def client():
    return TestClient(app)


def test_fastapi_shadow_endpoints_integration(client):
    """Test /v1/risk/shadow/eval and /v1/risk/shadow/status endpoints."""
    sim = ObfuscatedTrafficStreamSimulator(seed=99)
    tx, meta = sim.generate_transaction(1)

    payload = {
        "transaction": tx.model_dump(),
        "request_id": "REQ-SHADOW-INT-001",
        "idempotency_key": "IDEMP-SHADOW-INT-001",
    }

    # 1. Post to shadow evaluation endpoint
    response = client.post("/v1/risk/shadow/eval", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "customer_decision" in data
    assert "shadow_telemetry" in data
    assert data["shadow_telemetry"]["transaction_id"] == tx.transaction_id

    # 2. Check shadow status endpoint
    status_resp = client.get("/v1/risk/shadow/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "RUNNING"
    assert status_data["total_evaluated"] >= 1


def test_shadow_streaming_and_report_generation():
    """Test full traffic streaming simulator and comprehensive report generation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        telemetry_file = Path(tmpdir) / "shadow_records.jsonl"
        rep_json = Path(tmpdir) / "shadow_report.json"
        rep_md = Path(tmpdir) / "shadow_report.md"

        mgr = ShadowModeManager(telemetry_file=telemetry_file)
        sim = ObfuscatedTrafficStreamSimulator(seed=42)

        # Warm up coordinator
        warm_tx, _ = sim.generate_transaction(0)
        mgr.evaluate(warm_tx)

        # Reset telemetry file for clean test
        telemetry_file.unlink()

        # Stream 25 transactions
        pairs = [sim.generate_transaction(i) for i in range(1, 26)]
        eval_metas = []
        for tx, meta in pairs:
            eval_metas.append({
                "transaction_id": meta.transaction_id,
                "scenario_class": meta.scenario_class,
                "is_ground_truth_fraud": meta.is_ground_truth_fraud,
                "is_benign_sharing": meta.is_benign_sharing,
            })
            mgr.evaluate(tx)

        # Monitor processes telemetry and generates reports
        monitor = ShadowTelemetryMonitor(telemetry_file=telemetry_file)
        report = monitor.generate_report(
            external_metadata=eval_metas,
            output_json=rep_json,
            output_md=rep_md,
        )

        assert report["total_transactions_evaluated"] == 25
        assert rep_json.exists()
        assert rep_md.exists()

        # Check report metrics
        assert report["latency_metrics_ms"]["p50"] < 50.0
        assert "policy_divergence" in report
        assert "action_breakdown" in report
        assert report["adjudication_and_accuracy"]["ground_truth_evaluated"] is True
