"""Dynamic friction and decision routing policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.fusion.config import FusionThresholdConfig


@dataclass
class DecisionRoutingBreakdown:
    """Breakdown of decision counts and policy friction statistics."""
    total_transactions: int
    allow_count: int
    allow_pct: float
    step_up_count: int
    step_up_pct: float
    review_count: int
    review_pct: float
    decline_count: int
    decline_pct: float
    overall_friction_pct: float
    legitimate_user_friction_pct: float
    fraud_block_plus_challenge_rate: float


class DecisionRouter:
    """Routes unified risk scores into dynamic friction actions."""

    def __init__(self, thresholds: FusionThresholdConfig | None = None) -> None:
        self.thresholds = thresholds or FusionThresholdConfig()

    def route_score(self, risk_score: float, hard_action: Optional[str] = None) -> str:
        """Map continuous risk score R into policy action."""
        if hard_action is not None:
            return hard_action

        if risk_score < self.thresholds.allow_max_score:
            return "ALLOW"
        elif risk_score < self.thresholds.step_up_max_score:
            return "STEP_UP_2FA"
        elif risk_score < self.thresholds.review_max_score:
            return "MANUAL_REVIEW"
        else:
            return "DECLINE"

    def evaluate_routing_policy(
        self,
        risk_scores: np.ndarray,
        y_true: np.ndarray,
        hard_actions: List[Optional[str]] | None = None,
    ) -> DecisionRoutingBreakdown:
        """Compute decision distribution and friction efficiency metrics."""
        n_total = len(risk_scores)
        if n_total == 0:
            return DecisionRoutingBreakdown(0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

        hard_list = hard_actions or [None] * n_total
        actions = [self.route_score(float(s), hard_list[i]) for i, s in enumerate(risk_scores)]
        action_arr = np.array(actions)

        allow_mask = (action_arr == "ALLOW")
        step_up_mask = (action_arr == "STEP_UP_2FA")
        review_mask = (action_arr == "MANUAL_REVIEW")
        decline_mask = (action_arr == "DECLINE")
        friction_mask = ~allow_mask

        legit_mask = (y_true == 0)
        fraud_mask = (y_true == 1)

        n_legit = int(np.sum(legit_mask))
        n_fraud = int(np.sum(fraud_mask))

        legit_friction = float(np.sum(friction_mask & legit_mask) / n_legit) if n_legit > 0 else 0.0
        fraud_caught = float(np.sum(friction_mask & fraud_mask) / n_fraud) if n_fraud > 0 else 0.0

        return DecisionRoutingBreakdown(
            total_transactions=n_total,
            allow_count=int(np.sum(allow_mask)),
            allow_pct=round(float(np.mean(allow_mask)), 4),
            step_up_count=int(np.sum(step_up_mask)),
            step_up_pct=round(float(np.mean(step_up_mask)), 4),
            review_count=int(np.sum(review_mask)),
            review_pct=round(float(np.mean(review_mask)), 4),
            decline_count=int(np.sum(decline_mask)),
            decline_pct=round(float(np.mean(decline_mask)), 4),
            overall_friction_pct=round(float(np.mean(friction_mask)), 4),
            legitimate_user_friction_pct=round(legit_friction, 4),
            fraud_block_plus_challenge_rate=round(fraud_caught, 4),
        )
