"""Deterministic evidence-to-reason-code mapping and investigator narrative generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class StructuredReasonCode:
    """Standardized machine-readable fraud or policy reason code."""
    code_id: str
    category: str                   # "TRANSACTION", "BEHAVIORAL", "GRAPH", "RULE", "POLICY"
    short_description: str
    detailed_rationale: str
    evidence_source: str            # e.g., "P4_XGBoost", "P5_Events", "P6_Graph", "RuleEngine"
    severity: str                   # "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"


class ReasonCodeEngine:
    """Maps structured model and rule evidence into standardized reason codes and narratives."""

    REASON_CATALOG: Dict[str, StructuredReasonCode] = {
        "RC-TXN-001": StructuredReasonCode(
            code_id="RC-TXN-001",
            category="TRANSACTION",
            short_description="High-value transaction payload anomaly",
            detailed_rationale="Transaction amount significantly deviates from historical baseline distributions.",
            evidence_source="Phase 4 XGBoost",
            severity="HIGH",
        ),
        "RC-VELOCITY-002": StructuredReasonCode(
            code_id="RC-VELOCITY-002",
            category="BEHAVIORAL",
            short_description="Elevated velocity burst",
            detailed_rationale="Rapid transaction velocity observed within a short temporal window.",
            evidence_source="Phase 3 Features / Phase 5",
            severity="HIGH",
        ),
        "RC-BEHAV-003": StructuredReasonCode(
            code_id="RC-BEHAV-003",
            category="BEHAVIORAL",
            short_description="Anomalous pre-transaction authentication sequence",
            detailed_rationale="Account exhibited failed logins or credential updates immediately preceding checkout.",
            evidence_source="Phase 5 Behavioral IF",
            severity="HIGH",
        ),
        "RC-GRAPH-004": StructuredReasonCode(
            code_id="RC-GRAPH-004",
            category="GRAPH",
            short_description="Multi-account device convergence",
            detailed_rationale="Device is linked to three or more unrelated accounts in the point-in-time entity graph.",
            evidence_source="Phase 6 Graph Feature Store",
            severity="HIGH",
        ),
        "RC-GRAPH-005": StructuredReasonCode(
            code_id="RC-GRAPH-005",
            category="GRAPH",
            short_description="Freight forwarder / reseller mule address match",
            detailed_rationale="Shipping destination matches known multi-account commercial forwarding infrastructure.",
            evidence_source="Phase 6 Graph Feature Store",
            severity="MEDIUM",
        ),
        "RC-RULE-006": StructuredReasonCode(
            code_id="RC-RULE-006",
            category="RULE",
            short_description="Emulator environment detected on transaction",
            detailed_rationale="Client telemetry identifies software emulation or rooted runtime environment.",
            evidence_source="Deterministic Rule Engine",
            severity="HIGH",
        ),
        "RC-SAFE-007": StructuredReasonCode(
            code_id="RC-SAFE-007",
            category="POLICY",
            short_description="Established customer trust profile",
            detailed_rationale="Mature account age, trusted hardware history, and low relational risk.",
            evidence_source="Deterministic Rule Engine",
            severity="INFORMATIONAL",
        ),
    }

    def generate_reason_codes(
        self,
        risk_score: float,
        p4_shap_top_features: List[str],
        p5_events_summary: List[str],
        p6_shared_entities: List[str],
        rule_triggers: List[str],
    ) -> List[StructuredReasonCode]:
        """Map evidence objects deterministically to structured reason codes."""
        codes: List[StructuredReasonCode] = []

        # Rule Triggers
        if any("EMULATOR" in r for r in rule_triggers):
            codes.append(self.REASON_CATALOG["RC-RULE-006"])
        if any("VIP" in r for r in rule_triggers) or risk_score < 300:
            codes.append(self.REASON_CATALOG["RC-SAFE-007"])

        # Graph Evidence
        if any("Device" in s for s in p6_shared_entities) or any("HIGH_FAN_OUT" in s for s in p6_shared_entities):
            codes.append(self.REASON_CATALOG["RC-GRAPH-004"])
        if any("FREIGHT_FORWARDER" in s for s in p6_shared_entities) or any("Address" in s for s in p6_shared_entities):
            codes.append(self.REASON_CATALOG["RC-GRAPH-005"])

        # Behavioral Sequence Evidence
        if any("LOGIN_FAILED" in e or "PASSWORD" in e for e in p5_events_summary):
            codes.append(self.REASON_CATALOG["RC-BEHAV-003"])
        if any("velocity" in f.lower() for f in p4_shap_top_features) or any("BURST" in r for r in rule_triggers):
            codes.append(self.REASON_CATALOG["RC-VELOCITY-002"])

        # Transaction ML Evidence
        if any("amount" in f.lower() for f in p4_shap_top_features) or risk_score >= 800:
            codes.append(self.REASON_CATALOG["RC-TXN-001"])

        # Deduplicate preserving order
        seen = set()
        deduped = []
        for c in codes:
            if c.code_id not in seen:
                seen.add(c.code_id)
                deduped.append(c)

        return deduped

    def generate_analyst_narrative(
        self,
        transaction_id: str,
        risk_score: float,
        decision_action: str,
        reason_codes: List[StructuredReasonCode],
        dominant_modality: str,
    ) -> str:
        """Construct clear, natural-language narrative for SOC fraud analysts."""
        if decision_action == "ALLOW":
            return (
                f"Transaction {transaction_id} received a low risk score of {risk_score:.0f}/1000 "
                f"({decision_action}). Entity operates on trusted infrastructure with no anomalous "
                f"behavioral or relational flags. Action: Allow frictionless checkout."
            )

        reasons_text = "; ".join([f"{c.short_description} ({c.code_id})" for c in reason_codes[:3]])
        return (
            f"Transaction {transaction_id} evaluated with elevated risk score of {risk_score:.0f}/1000 "
            f"(Decision: {decision_action}). Primary risk driver: {dominant_modality}. "
            f"Key contributing indicators: {reasons_text}. "
            f"Recommended operational action: Proceed with {decision_action} policy enforcement."
        )
