"""Deadline manager and graceful fallback degradation policy engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time
from typing import Any, Dict, List, Optional, Tuple


class DegradationState(str, Enum):
    """Formalized service degradation states."""
    FULL = "FULL"
    PARTIAL_BEHAVIOR = "PARTIAL_BEHAVIOR"
    PARTIAL_GRAPH = "PARTIAL_GRAPH"
    TRANSACTION_ONLY = "TRANSACTION_ONLY"
    CRITICAL_FAILURE = "CRITICAL_FAILURE"


class DeadlineManager:
    """Tracks time budget and enforces deadline propagation across pipeline stages."""

    def __init__(self, total_budget_ms: float = 45.0) -> None:
        self.total_budget_ms = total_budget_ms
        self.start_time = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time since request start in milliseconds."""
        return (time.perf_counter() - self.start_time) * 1000.0

    @property
    def remaining_ms(self) -> float:
        """Remaining deadline budget in milliseconds."""
        return max(0.0, self.total_budget_ms - self.elapsed_ms)

    def is_expired(self) -> bool:
        """True if total request budget has been exceeded."""
        return self.remaining_ms <= 0.0


@dataclass
class DegradationEvaluation:
    """Result of degradation policy evaluation."""
    state: DegradationState
    policy_name: str
    available_modalities: List[str]
    unavailable_modalities: List[str]
    is_degraded: bool
    fallback_risk_score: Optional[float] = None
    fallback_action: Optional[str] = None


class DegradationPolicyEngine:
    """Evaluates fallback decisions when components timeout or fail."""

    def evaluate_modality_availability(
        self,
        p4_available: bool,
        p5_available: bool,
        p6_available: bool,
        p7_available: bool,
    ) -> DegradationEvaluation:
        """Determine degradation state from modality status."""
        avail: List[str] = []
        unavail: List[str] = []

        if p4_available: avail.append("P4_TRANSACTION")
        else: unavail.append("P4_TRANSACTION")

        if p5_available: avail.append("P5_BEHAVIORAL")
        else: unavail.append("P5_BEHAVIORAL")

        if p6_available: avail.append("P6_GRAPH")
        else: unavail.append("P6_GRAPH")

        if p7_available: avail.append("P7_GNN")
        else: unavail.append("P7_GNN")

        if p4_available and p5_available and p6_available and p7_available:
            return DegradationEvaluation(
                state=DegradationState.FULL,
                policy_name="NORMAL_PHASE8_FUSION",
                available_modalities=avail,
                unavailable_modalities=unavail,
                is_degraded=False,
            )

        if p4_available and not p5_available and p6_available:
            return DegradationEvaluation(
                state=DegradationState.PARTIAL_BEHAVIOR,
                policy_name="PARTIAL_FUSION_NO_BEHAVIOR_V1",
                available_modalities=avail,
                unavailable_modalities=unavail,
                is_degraded=True,
            )

        if p4_available and p5_available and not p6_available:
            return DegradationEvaluation(
                state=DegradationState.PARTIAL_GRAPH,
                policy_name="PARTIAL_FUSION_NO_GRAPH_V1",
                available_modalities=avail,
                unavailable_modalities=unavail,
                is_degraded=True,
            )

        if p4_available and not p5_available and not p6_available:
            return DegradationEvaluation(
                state=DegradationState.TRANSACTION_ONLY,
                policy_name="TXN_RULE_FALLBACK_V1",
                available_modalities=avail,
                unavailable_modalities=unavail,
                is_degraded=True,
            )

        # Critical failure: P4 unavailable
        return DegradationEvaluation(
            state=DegradationState.CRITICAL_FAILURE,
            policy_name="FAIL_SAFE_MANUAL_REVIEW_V1",
            available_modalities=avail,
            unavailable_modalities=unavail,
            is_degraded=True,
            fallback_risk_score=650.0,
            fallback_action="MANUAL_REVIEW",
        )
