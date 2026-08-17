"""Unit tests for Dynamic Friction Decision Router."""

import numpy as np
import pytest

from src.fusion.config import FusionThresholdConfig
from src.fusion.router import DecisionRouter


def test_decision_router_score_thresholds():
    """Verify routing boundaries for discrete risk actions."""
    router = DecisionRouter(FusionThresholdConfig(allow_max_score=300.0, step_up_max_score=600.0, review_max_score=800.0))

    assert router.route_score(150.0) == "ALLOW"
    assert router.route_score(450.0) == "STEP_UP_2FA"
    assert router.route_score(700.0) == "MANUAL_REVIEW"
    assert router.route_score(900.0) == "DECLINE"
    assert router.route_score(150.0, hard_action="DECLINE") == "DECLINE"


def test_decision_router_policy_breakdown_metrics():
    """Verify routing statistics and friction calculations."""
    router = DecisionRouter()
    scores = np.array([100.0, 400.0, 700.0, 950.0])
    y_true = np.array([0, 0, 1, 1])

    breakdown = router.evaluate_routing_policy(scores, y_true)
    assert breakdown.total_transactions == 4
    assert breakdown.allow_count == 1
    assert breakdown.step_up_count == 1
    assert breakdown.review_count == 1
    assert breakdown.decline_count == 1
    assert breakdown.fraud_block_plus_challenge_rate == 1.0  # Both frauds (700, 950) caught in review/decline
