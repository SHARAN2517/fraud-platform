"""Unit tests for deadline management and degradation policy engine."""

import time
import pytest
from src.serving.degradation import DeadlineManager, DegradationPolicyEngine, DegradationState


def test_deadline_manager_remaining_budget():
    """Verify deadline manager tracks remaining budget and expiration."""
    mgr = DeadlineManager(total_budget_ms=10.0)
    assert mgr.remaining_ms > 0.0
    assert not mgr.is_expired()

    time.sleep(0.015)  # 15ms sleep exceeds 10ms budget
    assert mgr.is_expired()
    assert mgr.remaining_ms == 0.0


def test_degradation_policy_transitions():
    """Verify degradation policy transitions across availability states."""
    engine = DegradationPolicyEngine()

    # 1. Full
    res_full = engine.evaluate_modality_availability(True, True, True, True)
    assert res_full.state == DegradationState.FULL
    assert not res_full.is_degraded

    # 2. Partial behavior
    res_pb = engine.evaluate_modality_availability(True, False, True, True)
    assert res_pb.state == DegradationState.PARTIAL_BEHAVIOR
    assert res_pb.is_degraded

    # 3. Transaction only
    res_to = engine.evaluate_modality_availability(True, False, False, False)
    assert res_to.state == DegradationState.TRANSACTION_ONLY
    assert res_to.is_degraded

    # 4. Critical failure (P4 down)
    res_crit = engine.evaluate_modality_availability(False, False, False, False)
    assert res_crit.state == DegradationState.CRITICAL_FAILURE
    assert res_crit.fallback_action == "MANUAL_REVIEW"
    assert res_crit.fallback_risk_score == 650.0
