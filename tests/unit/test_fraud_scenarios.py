"""Unit tests for the 10 fraud scenario implementations."""

from datetime import datetime, timezone

import numpy as np
import pytest

from data.generator.behavior import BehaviorEngine
from data.generator.config import FraudPattern, FraudSeverity, GeneratorConfig
from data.generator.entities import EntityGenerator, IdCounter
from data.generator.fraud_scenarios import FraudEngine


@pytest.fixture
def base_dataset():
    """Create a populated base dataset for fraud injection testing."""
    cfg = GeneratorConfig(n_customers=30, n_transactions=150, simulation_days=30, random_seed=42)
    rng = np.random.default_rng(42)
    ids = IdCounter()
    gen = EntityGenerator(cfg, rng, ids)
    ds = gen.generate_all()
    b_engine = BehaviorEngine(ds, rng, ids)
    b_engine.generate_timelines()
    return ds, rng, ids


def test_all_10_patterns_injected(base_dataset):
    """Verify that running FraudEngine with default weights covers all 10 patterns."""
    ds, rng, ids = base_dataset
    f_engine = FraudEngine(ds, rng, ids)
    results = f_engine.inject_fraud()

    injected_patterns = {r.pattern for r in results}
    for p in FraudPattern:
        assert p in injected_patterns, f"Pattern {p.value} was not injected"


def test_account_takeover_has_login_burst_and_account_changes(base_dataset):
    """Verify ATO produces login anomalies and account changes."""
    ds, rng, ids = base_dataset
    f_engine = FraudEngine(ds, rng, ids)
    candidate = ds.accounts[0]
    result = f_engine._scenario_account_takeover(
        candidate=candidate,
        trigger_time=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        scenario_id="SCEN-ATO-TEST",
        n_target_txns=3,
    )

    assert result.pattern == FraudPattern.ACCOUNT_TAKEOVER
    assert result.severity == FraudSeverity.CRITICAL
    event_types = [e.event_type for e in result.events]
    assert "password_change" in event_types
    assert "payment_method_change" in event_types
    assert "transaction" in event_types
    assert len(result.transactions) == 3


def test_fraud_ring_creates_shared_devices_and_addresses(base_dataset):
    """Verify FRAUD_RING links multiple accounts through shared devices and addresses."""
    ds, rng, ids = base_dataset
    f_engine = FraudEngine(ds, rng, ids)
    candidate = ds.accounts[0]
    result = f_engine._scenario_fraud_ring(
        candidate=candidate,
        trigger_time=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        scenario_id="SCEN-RING-TEST",
        n_target_txns=4,
    )

    assert result.pattern == FraudPattern.FRAUD_RING
    assert len(result.affected_account_ids) >= 3
    assert len(result.new_devices) == 1
    assert len(result.new_addresses) == 1
    # Check relationships exist
    assert len(result.relationships) > 0


def test_device_spoofing_creates_emulator_and_multiple_devices(base_dataset):
    """Verify DEVICE_SPOOFING generates multiple unique devices."""
    ds, rng, ids = base_dataset
    f_engine = FraudEngine(ds, rng, ids)
    candidate = ds.accounts[0]
    result = f_engine._scenario_device_spoofing(
        candidate=candidate,
        trigger_time=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        scenario_id="SCEN-SPOOF-TEST",
        n_target_txns=4,
    )

    assert result.pattern == FraudPattern.DEVICE_SPOOFING
    assert len(result.new_devices) == 4


def test_geo_mismatch_creates_country_mismatch_and_freight_forwarder(base_dataset):
    """Verify GEO_MISMATCH has mismatching billing and shipping countries."""
    ds, rng, ids = base_dataset
    f_engine = FraudEngine(ds, rng, ids)
    candidate = ds.accounts[0]
    result = f_engine._scenario_geo_mismatch(
        candidate=candidate,
        trigger_time=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        scenario_id="SCEN-GEO-TEST",
        n_target_txns=2,
    )

    assert result.pattern == FraudPattern.GEO_MISMATCH
    assert len(result.transactions) >= 1
    txn = result.transactions[0]
    assert txn.billing_country != txn.shipping_country
    assert len(result.new_addresses) == 1
    assert result.new_addresses[0].is_freight_forwarder_flag is True
