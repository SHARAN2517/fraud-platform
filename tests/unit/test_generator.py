"""Unit tests for core synthetic data generator modules."""

from datetime import datetime, timezone

import numpy as np
import pytest

from data.generator.behavior import BehaviorEngine
from data.generator.config import (
    CustomerSegment,
    FraudPattern,
    FraudSeverity,
    GeneratorConfig,
)
from data.generator.entities import (
    EntityGenerator,
    GeneratedDataset,
    IdCounter,
)
from data.generator.orchestrator import SimulationOrchestrator, generate_dataset


def test_generator_config_defaults_and_extensions():
    """Verify GeneratorConfig defaults, new fields, and validation."""
    cfg = GeneratorConfig()
    assert cfg.n_customers == 10_000
    assert cfg.n_transactions == 100_000
    assert cfg.fraud_rate == 0.05
    assert cfg.random_seed == 42
    assert len(cfg.pattern_weights) == 10
    assert cfg.simulation_days == 90
    assert cfg.n_merchants == 50
    assert cfg.dataset_name == "default"


def test_generator_config_invalid_fraud_rate():
    """fraud_rate must be in (0, 1)."""
    with pytest.raises(ValueError, match="fraud_rate must be in"):
        GeneratorConfig(fraud_rate=1.5)
    with pytest.raises(ValueError, match="fraud_rate must be in"):
        GeneratorConfig(fraud_rate=0.0)


def test_generator_config_invalid_splits():
    """Split ratios must sum to 1.0."""
    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        GeneratorConfig(train_ratio=0.8, validation_ratio=0.3, test_ratio=0.1, drift_test_ratio=0.1)


def test_entity_generation_counts_and_types():
    """Verify EntityGenerator creates all entity types with expected relations."""
    cfg = GeneratorConfig(n_customers=25, n_transactions=100, n_merchants=5)
    rng = np.random.default_rng(42)
    ids = IdCounter()
    gen = EntityGenerator(cfg, rng, ids)
    ds = gen.generate_all()

    assert len(ds.customers) == 25
    assert len(ds.accounts) == 25
    assert len(ds.devices) >= 25
    assert len(ds.payment_tokens) >= 25
    assert len(ds.addresses) >= 25
    assert len(ds.merchants) == 5
    assert len(ds.sellers) >= 5
    assert len(ds.products) >= 5

    # Check segment types are enum instances
    for c in ds.customers:
        assert isinstance(c.segment, CustomerSegment)
        assert len(c.country) == 2 or len(c.country) == 3


def test_behavior_engine_chronological_ordering():
    """Verify BehaviorEngine produces sessions and events in chronological order."""
    cfg = GeneratorConfig(n_customers=15, n_transactions=50, simulation_days=14)
    rng = np.random.default_rng(42)
    ids = IdCounter()
    gen = EntityGenerator(cfg, rng, ids)
    ds = gen.generate_all()

    engine = BehaviorEngine(ds, rng, ids)
    engine.generate_timelines()

    assert len(ds.sessions) > 0
    assert len(ds.events) > 0
    assert len(ds.transactions) > 0

    # Verify transactions are sorted
    for i in range(len(ds.transactions) - 1):
        assert ds.transactions[i].timestamp <= ds.transactions[i + 1].timestamp

    # Verify events within each session are monotonic
    for s in ds.sessions:
        for i in range(len(s.events) - 1):
            assert s.events[i].timestamp <= s.events[i + 1].timestamp


def test_reproducibility():
    """Same random_seed must produce byte-identical results."""
    cfg1 = GeneratorConfig(n_customers=20, n_transactions=50, random_seed=123, dataset_name="run1")
    cfg2 = GeneratorConfig(n_customers=20, n_transactions=50, random_seed=123, dataset_name="run2")

    ds1, r1, s1 = SimulationOrchestrator(cfg1).run(export=False)
    ds2, r2, s2 = SimulationOrchestrator(cfg2).run(export=False)

    assert len(ds1.transactions) == len(ds2.transactions)
    for t1, t2 in zip(ds1.transactions, ds2.transactions):
        assert t1.transaction_id == t2.transaction_id
        assert t1.amount == t2.amount
        assert t1.timestamp == t2.timestamp
        assert t1.account_id == t2.account_id
