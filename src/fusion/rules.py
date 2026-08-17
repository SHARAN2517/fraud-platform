"""Deterministic policy rule engine, hard overrides, and investigator reason codes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class RuleEvaluationResult:
    """Result of deterministic rule policy evaluation on a transaction."""
    hard_override_action: Optional[str] = None  # "ALLOW", "DECLINE", or None
    hard_override_score: Optional[float] = None  # e.g., 0.0 or 1000.0
    risk_boost_score: float = 0.0                # Additive score adjustments
    triggered_rules: List[str] = field(default_factory=list)
    reason_codes: List[str] = field(default_factory=list)


class DeterministicRuleEngine:
    """Evaluates business heuristics, fraud ring overrides, and security whitelists."""

    def evaluate_transaction(
        self,
        txn_props: Dict[str, Any],
        device_props: Dict[str, Any] | None = None,
        address_props: Dict[str, Any] | None = None,
        graph_metrics: Dict[str, Any] | None = None,
    ) -> RuleEvaluationResult:
        """Evaluate deterministic rules with strict precedence."""
        dev = device_props or {}
        addr = address_props or {}
        g_met = graph_metrics or {}

        triggered: List[str] = []
        reason_codes: List[str] = []
        hard_action: Optional[str] = None
        hard_score: Optional[float] = None
        boost_score: float = 0.0

        amount = float(txn_props.get("amount", 0.0))
        is_emulator = bool(dev.get("is_emulator_flag", False))
        is_ff = bool(addr.get("is_freight_forwarder_flag", False))
        shared_dev_accs = int(g_met.get("graph_max_shared_device_accounts", 0))
        shared_peers = int(g_met.get("graph_total_shared_entity_peers", 0))
        account_age_days = float(txn_props.get("account_age_days", 30.0))
        is_vip = bool(txn_props.get("is_vip", False))

        # 1. HARD DECLINE RULE: Emulator + High Velocity / High Amount
        if is_emulator and amount > 500.0:
            hard_action = "DECLINE"
            hard_score = 1000.0
            triggered.append("RULE_HARD_BLOCK_EMULATOR_HIGH_AMOUNT")
            reason_codes.append("RC_EMULATOR_ENVIRONMENT_SUSPECTED")
            reason_codes.append("RC_HIGH_VALUE_TRANSACTION")
            return RuleEvaluationResult(
                hard_override_action=hard_action,
                hard_override_score=hard_score,
                risk_boost_score=boost_score,
                triggered_rules=triggered,
                reason_codes=reason_codes,
            )

        # 2. HARD DECLINE RULE: Coordinated Multi-Account Fraud Ring (≥ 3 accounts on emulator + freight forwarder)
        if shared_dev_accs >= 3 and is_emulator and is_ff:
            hard_action = "DECLINE"
            hard_score = 1000.0
            triggered.append("RULE_HARD_BLOCK_COORDINATED_FRAUD_RING")
            reason_codes.append("RC_FRAUD_RING_INFRASTRUCTURE_CLUSTER")
            reason_codes.append("RC_FREIGHT_FORWARDER_RESALE_RISK")
            return RuleEvaluationResult(
                hard_override_action=hard_action,
                hard_override_score=hard_score,
                risk_boost_score=boost_score,
                triggered_rules=triggered,
                reason_codes=reason_codes,
            )

        # 3. HARD ALLOW RULE: Trusted VIP Whitelist with mature history & low risk
        if is_vip and account_age_days > 180.0 and not is_emulator and shared_dev_accs <= 2:
            hard_action = "ALLOW"
            hard_score = 0.0
            triggered.append("RULE_HARD_ALLOW_TRUSTED_VIP")
            reason_codes.append("RC_TRUSTED_VIP_CUSTOMER")
            return RuleEvaluationResult(
                hard_override_action=hard_action,
                hard_override_score=hard_score,
                risk_boost_score=boost_score,
                triggered_rules=triggered,
                reason_codes=reason_codes,
            )

        # 4. SOFT RISK BOOSTS (Additive score contributions)
        # Soft Boost: Multi-Account Reseller Mule Convergence
        if shared_peers >= 3 and is_ff:
            boost_score += 250.0
            triggered.append("RULE_SOFT_BOOST_RESELLER_MULE_CONVERGENCE")
            reason_codes.append("RC_MULTI_ACCOUNT_ADDRESS_CONVERGENCE")

        # Soft Boost: Device Emulator Alone
        if is_emulator:
            boost_score += 200.0
            triggered.append("RULE_SOFT_BOOST_EMULATOR_PRESENT")
            reason_codes.append("RC_EMULATOR_ENVIRONMENT_SUSPECTED")

        return RuleEvaluationResult(
            hard_override_action=hard_action,
            hard_override_score=hard_score,
            risk_boost_score=boost_score,
            triggered_rules=triggered,
            reason_codes=reason_codes,
        )
