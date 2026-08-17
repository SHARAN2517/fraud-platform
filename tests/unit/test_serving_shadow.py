"""Unit tests for Staging Shadow Mode manager, telemetry, and isolation invariants."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import numpy as np
import pytest

from src.serving.schemas import TransactionPayload
from src.serving.shadow import ShadowEvaluationRecord, ShadowModeManager
from src.serving.shadow_monitor import compute_psi, ShadowTelemetryMonitor
from src.serving.shadow_traffic_stream import ObfuscatedTrafficStreamSimulator


def _sample_tx(txn_id: str = "TXN-UNIT-001", amount: float = 45.00) -> TransactionPayload:
    return TransactionPayload(
        transaction_id=txn_id,
        account_id="ACC-000100",
        amount=amount,
        currency="USD",
        timestamp="2025-03-09T12:00:00Z",
        merchant_id="MERCH-001",
        device_id="DEV-0001",
        payment_token="PT-UNIT-001",
        shipping_address_id="ADDR-001",
        billing_address_id="ADDR-001",
        ip_address="192.0.2.1",
        is_emulator=False,
        is_freight_forwarder=False,
        session_id="SESS-UNIT-001",
    )


def test_shadow_isolation_invariant():
    """Verify that shadow evaluation never mutates the primary legacy decision."""
    with tempfile.TemporaryDirectory() as tmpdir:
        telemetry_file = Path(tmpdir) / "shadow_records.jsonl"
        mgr = ShadowModeManager(telemetry_file=telemetry_file)

        tx = _sample_tx(amount=45.00)
        cust_decision, record = mgr.evaluate(tx, legacy_decision="ALLOW", legacy_risk=50)

        # Primary customer decision is 100% isolated
        assert cust_decision == "ALLOW"
        assert record.legacy_decision == "ALLOW"
        assert record.transaction_id == "TXN-UNIT-001"
        assert record.signal_status in (
            "FULL",
            "DEGRADED_BEHAVIORAL",
            "DEGRADED_GRAPH",
            "TRANSACTION_ONLY",
            "PARTIAL_BEHAVIOR",
            "PARTIAL_GRAPH",
        )
        assert telemetry_file.exists()


def test_shadow_append_only_persistence():
    """Verify that multiple evaluations generate distinct append-only records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        telemetry_file = Path(tmpdir) / "shadow_records.jsonl"
        mgr = ShadowModeManager(telemetry_file=telemetry_file)

        for i in range(5):
            tx = _sample_tx(txn_id=f"TXN-PERSIST-{i:03d}")
            mgr.evaluate(tx)

        lines = [l for l in telemetry_file.read_text(encoding="utf-8").split("\n") if l.strip()]
        assert len(lines) == 5

        # Verify JSON schema of persisted records
        for line in lines:
            d = json.loads(line)
            assert "transaction_id" in d
            assert "legacy_decision" in d
            assert "shadow_decision" in d
            assert "shadow_risk" in d
            assert "latency_ms" in d
            assert "ood_score" in d


def test_traffic_simulator_zero_label_leakage():
    """Verify simulator generates pure TransactionEvent payloads with no scenario leakage."""
    sim = ObfuscatedTrafficStreamSimulator(seed=123)
    tx, meta = sim.generate_transaction(1, forced_scenario="FRAUD_RING")

    # Transaction event has zero scenario or fraud tags
    tx_dict = tx.model_dump()
    assert "scenario" not in tx_dict
    assert "is_fraud" not in tx_dict
    assert "fraud_scenario" not in tx_dict

    # Meta holds evaluation attributes externally
    assert meta.scenario_class == "FRAUD_RING"
    assert meta.is_ground_truth_fraud is True


def test_compute_psi_bounds():
    """Verify Population Stability Index mathematical calculation and bounds."""
    expected = np.random.normal(100, 15, size=1000)
    actual_same = np.random.normal(100, 15, size=1000)
    actual_drifted = np.random.normal(150, 25, size=1000)

    psi_same = compute_psi(actual_same, expected)
    psi_drift = compute_psi(actual_drifted, expected)

    assert psi_same >= 0.0
    assert psi_same < 0.10  # Stable
    assert psi_drift > 0.25  # Significant drift
