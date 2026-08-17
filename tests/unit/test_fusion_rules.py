"""Unit tests for Deterministic Rule Engine and policy overrides."""

import pytest

from src.fusion.rules import DeterministicRuleEngine


def test_hard_block_emulator_high_amount_rule():
    """Verify hard block rule on emulator + high amount transaction."""
    engine = DeterministicRuleEngine()
    res = engine.evaluate_transaction(
        txn_props={"amount": 750.0},
        device_props={"is_emulator_flag": True},
    )

    assert res.hard_override_action == "DECLINE"
    assert res.hard_override_score == 1000.0
    assert "RULE_HARD_BLOCK_EMULATOR_HIGH_AMOUNT" in res.triggered_rules
    assert "RC_EMULATOR_ENVIRONMENT_SUSPECTED" in res.reason_codes


def test_hard_block_fraud_ring_rule():
    """Verify hard block rule on coordinated fraud ring infrastructure."""
    engine = DeterministicRuleEngine()
    res = engine.evaluate_transaction(
        txn_props={"amount": 120.0},
        device_props={"is_emulator_flag": True},
        address_props={"is_freight_forwarder_flag": True},
        graph_metrics={"graph_max_shared_device_accounts": 4},
    )

    assert res.hard_override_action == "DECLINE"
    assert res.hard_override_score == 1000.0
    assert "RULE_HARD_BLOCK_COORDINATED_FRAUD_RING" in res.triggered_rules


def test_hard_allow_trusted_vip_rule():
    """Verify hard allow rule for trusted VIP customer."""
    engine = DeterministicRuleEngine()
    res = engine.evaluate_transaction(
        txn_props={"is_vip": True, "account_age_days": 400.0, "amount": 80.0},
        device_props={"is_emulator_flag": False},
        graph_metrics={"graph_max_shared_device_accounts": 1},
    )

    assert res.hard_override_action == "ALLOW"
    assert res.hard_override_score == 0.0
    assert "RULE_HARD_ALLOW_TRUSTED_VIP" in res.triggered_rules
