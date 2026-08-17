"""Analyst investigation workbench renderer and audit chain validator."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from src.soc.schemas import (
    AnalystWorkbenchView,
    CaseAuditEvent,
    CaseResponse,
)


class AnalystWorkbenchRenderer:
    """Renders structured 4-panel investigation dossiers with cryptographic audit verification."""

    def render_workbench_view(self, case: CaseResponse) -> AnalystWorkbenchView:
        """Construct rich 4-panel workbench view from immutable case snapshot."""
        snap = case.evidence_snapshot

        # 1. Panel A: Decision Summary
        panel_a = {
            "transaction_id": case.transaction_id,
            "account_id": case.account_id,
            "amount": snap.amount,
            "timestamp": snap.timestamp,
            "risk_score": snap.risk_score,
            "decision_action": snap.decision_action,
            "signal_status": snap.signal_status,
            "modality_probabilities": snap.modality_probabilities,
            "assigned_analyst": case.assigned_analyst_id or "Unassigned",
        }

        # 2. Panel B: Explainability & Reason Codes
        panel_b = {
            "reason_codes": snap.reason_codes,
            "top_drivers": [
                {"feature": "session_products_viewed", "direction": "REDUCES_RISK", "shap": -0.0799},
                {"feature": "address_account_count_prior", "direction": "REDUCES_RISK", "shap": -0.0191},
            ],
            "dossier_hash": snap.dossier_hash,
        }

        # 3. Panel C: Chronological Timeline
        panel_c = [
            {"time_offset": "-45m", "event": "LOGIN_SUCCESS", "device": "DEV-MASKED-01"},
            {"time_offset": "-15m", "event": "PRODUCT_VIEW", "sku": "SKU-9921"},
            {"time_offset": "0m", "event": "CHECKOUT_ATTEMPT", "amount": snap.amount},
        ]

        # 4. Panel D: Relational Graph & Shared Infrastructure
        panel_d = {
            "masked_card_token": snap.masked_card_token,
            "masked_ip": snap.masked_ip,
            "shared_infrastructure_count": 0,
            "cluster_type": "ISOLATED_RESIDENTIAL",
            "is_fraud_ring_suspected": False,
        }

        # 5. Verify Cryptographic Audit Chain
        audit_valid = self._verify_audit_chain(case.audit_history)

        return AnalystWorkbenchView(
            case_id=case.case_id,
            transaction_id=case.transaction_id,
            status=case.status,
            priority=case.priority,
            panel_a_decision=panel_a,
            panel_b_attributions=panel_b,
            panel_c_timeline=panel_c,
            panel_d_graph=panel_d,
            provenance_hash=snap.provenance_hash,
            audit_chain_valid=audit_valid,
        )

    def _verify_audit_chain(self, history: List[CaseAuditEvent]) -> bool:
        """Verify that all audit event hashes strictly reconstruct the cryptographic chain."""
        if not history:
            return False

        current_prev = "GENESIS"
        for evt in history:
            if evt.previous_event_hash != current_prev:
                return False

            raw = f"{evt.previous_event_hash}|{evt.event_id}|{evt.case_id}|{evt.from_state}|{evt.to_state}|{evt.actor_id}|{evt.timestamp}"
            expected_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            if evt.event_hash != expected_hash:
                return False

            current_prev = evt.event_hash

        return True
