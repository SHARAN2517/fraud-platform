"""Unit tests for dataset validation and anti-leakage checks."""

from datetime import datetime, timedelta, timezone

import pytest

from data.generator.config import GeneratorConfig
from data.generator.entities import AccountRecord, CustomerProfile, CustomerSegment, IdCounter, TransactionRecord
from data.generator.orchestrator import SimulationOrchestrator
from data.generator.validation import DatasetValidator


def test_full_pipeline_validation_passes():
    """Verify that an end-to-end simulation run passes all validation checks."""
    cfg = GeneratorConfig(n_customers=50, n_transactions=200, simulation_days=30, random_seed=42)
    orchestrator = SimulationOrchestrator(cfg)
    dataset, report, summary = orchestrator.run(export=False)

    assert report.is_valid is True
    assert len(report.errors) == 0
    assert report.total_checks == 6


def test_validation_detects_referential_integrity_break():
    """Verify validator catches orphan FKs in transactions."""
    cfg = GeneratorConfig(n_customers=20, n_transactions=50, simulation_days=14)
    orchestrator = SimulationOrchestrator(cfg)
    dataset, _, _ = orchestrator.run(export=False)

    # Inject invalid account reference into a transaction
    dataset.transactions[0].account_id = "ACC-NONEXISTENT"

    validator = DatasetValidator(dataset)
    report = validator.validate()

    assert report.is_valid is False
    assert any(e.category == "REFERENTIAL" for e in report.errors)


def test_validation_detects_data_leakage():
    """Verify validator catches transactions dated before entity creation."""
    cfg = GeneratorConfig(n_customers=20, n_transactions=50, simulation_days=14)
    orchestrator = SimulationOrchestrator(cfg)
    dataset, _, _ = orchestrator.run(export=False)

    # Move a transaction's timestamp way before its account created_at
    target_txn = dataset.transactions[0]
    acc = dataset._account_by_id[target_txn.account_id]
    target_txn.timestamp = acc.created_at - timedelta(days=100)

    validator = DatasetValidator(dataset)
    report = validator.validate()

    assert report.is_valid is False
    assert any(e.category == "DATA_LEAKAGE" for e in report.errors)
