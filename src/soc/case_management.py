"""Centralized Case Management state machine and cryptographically chained audit engine."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.graph.temporal_graph import _parse_ts
from src.soc.config import SOCConfig
from src.soc.schemas import (
    CaseAuditEvent,
    CaseCreateRequest,
    CasePriority,
    CaseResponse,
    CaseStatus,
    ImmutableEvidenceSnapshot,
    UserRole,
)


class InvalidStateTransitionError(Exception):
    """Raised when an illegal case lifecycle transition is attempted."""
    pass


class UnauthorizedActionError(Exception):
    """Raised when an actor role lacks permissions for the requested action."""
    pass


class CaseManagementEngine:
    """State machine managing case lifecycle, assignments, and audit trails."""

    VALID_TRANSITIONS: Dict[CaseStatus, Set[CaseStatus]] = {
        CaseStatus.QUEUED: {CaseStatus.ASSIGNED, CaseStatus.CANCELLED},
        CaseStatus.ASSIGNED: {CaseStatus.INVESTIGATING, CaseStatus.QUEUED, CaseStatus.CANCELLED},
        CaseStatus.INVESTIGATING: {
            CaseStatus.PENDING_INFORMATION,
            CaseStatus.ESCALATED,
            CaseStatus.RESOLVED_CONFIRMED_FRAUD,
            CaseStatus.RESOLVED_FALSE_POSITIVE,
            CaseStatus.RESOLVED_BENIGN_SHARED_ENTITY,
            CaseStatus.RESOLVED_ESCALATED,
        },
        CaseStatus.PENDING_INFORMATION: {CaseStatus.INVESTIGATING, CaseStatus.ESCALATED},
        CaseStatus.ESCALATED: {
            CaseStatus.INVESTIGATING,
            CaseStatus.RESOLVED_CONFIRMED_FRAUD,
            CaseStatus.RESOLVED_FALSE_POSITIVE,
            CaseStatus.RESOLVED_BENIGN_SHARED_ENTITY,
            CaseStatus.RESOLVED_ESCALATED,
        },
        CaseStatus.RESOLVED_CONFIRMED_FRAUD: set(),
        CaseStatus.RESOLVED_FALSE_POSITIVE: set(),
        CaseStatus.RESOLVED_BENIGN_SHARED_ENTITY: set(),
        CaseStatus.RESOLVED_ESCALATED: set(),
        CaseStatus.CANCELLED: set(),
    }

    def __init__(self, config: SOCConfig | None = None) -> None:
        self.config = config or SOCConfig()
        self.lock = threading.RLock()

        # In-memory case storage: (case_id -> CaseResponse)
        self.cases: Dict[str, CaseResponse] = {}
        # Index: transaction_id -> case_id
        self.txn_case_index: Dict[str, str] = {}
        self.case_counter = 0

    def create_case(self, req: CaseCreateRequest) -> CaseResponse:
        """Idempotently create an investigation case from an incoming serving alert."""
        with self.lock:
            # Check if transaction already has an active case
            if req.transaction_id in self.txn_case_index:
                existing_case_id = self.txn_case_index[req.transaction_id]
                return self.cases[existing_case_id]

            self.case_counter += 1
            case_id = f"CASE-{self.case_counter:05d}"
            now_iso = datetime.now(timezone.utc).isoformat()

            initial_event_id = f"EVT-{case_id}-001"
            init_hash = self._compute_event_hash(
                prev_hash="GENESIS",
                event_id=initial_event_id,
                case_id=case_id,
                from_state="NONE",
                to_state=CaseStatus.QUEUED.value,
                actor_id="SYSTEM",
                timestamp=now_iso,
            )

            audit_evt = CaseAuditEvent(
                event_id=initial_event_id,
                case_id=case_id,
                from_state="NONE",
                to_state=CaseStatus.QUEUED.value,
                actor_id="SYSTEM",
                actor_role="SYSTEM",
                timestamp=now_iso,
                reason="Automatic ingestion from serving threshold routing",
                previous_event_hash="GENESIS",
                event_hash=init_hash,
            )

            case_obj = CaseResponse(
                case_id=case_id,
                transaction_id=req.transaction_id,
                account_id=req.account_id,
                status=CaseStatus.QUEUED,
                priority=req.priority,
                created_at=now_iso,
                updated_at=now_iso,
                assigned_analyst_id=None,
                evidence_snapshot=req.evidence_snapshot,
                audit_history=[audit_evt],
                is_sla_breached=False,
            )

            self.cases[case_id] = case_obj
            self.txn_case_index[req.transaction_id] = case_id
            return case_obj

    def assign_case(
        self,
        case_id: str,
        analyst_id: str,
        actor_id: str,
        actor_role: UserRole = UserRole.ANALYST,
        notes: str | None = None,
    ) -> CaseResponse:
        """Assign or reassign an analyst to a case."""
        with self.lock:
            case = self._get_case_or_raise(case_id)
            # Allowed from QUEUED or ASSIGNED
            if case.status not in (CaseStatus.QUEUED, CaseStatus.ASSIGNED):
                raise InvalidStateTransitionError(
                    f"Cannot assign case {case_id} currently in state {case.status.value}"
                )

            now_iso = datetime.now(timezone.utc).isoformat()
            prev_evt = case.audit_history[-1]
            evt_id = f"EVT-{case_id}-{len(case.audit_history)+1:03d}"

            evt_hash = self._compute_event_hash(
                prev_hash=prev_evt.event_hash,
                event_id=evt_id,
                case_id=case_id,
                from_state=case.status.value,
                to_state=CaseStatus.ASSIGNED.value,
                actor_id=actor_id,
                timestamp=now_iso,
            )

            audit_evt = CaseAuditEvent(
                event_id=evt_id,
                case_id=case_id,
                from_state=case.status.value,
                to_state=CaseStatus.ASSIGNED.value,
                actor_id=actor_id,
                actor_role=actor_role.value,
                timestamp=now_iso,
                reason=f"Assigned to analyst {analyst_id}",
                notes=notes,
                previous_event_hash=prev_evt.event_hash,
                event_hash=evt_hash,
            )

            case.status = CaseStatus.ASSIGNED
            case.assigned_analyst_id = analyst_id
            case.updated_at = now_iso
            case.audit_history.append(audit_evt)
            return case

    def transition_state(
        self,
        case_id: str,
        target_state: CaseStatus,
        actor_id: str,
        actor_role: UserRole,
        reason: str,
        notes: str | None = None,
    ) -> CaseResponse:
        """Transition case state strictly validating state machine rules."""
        with self.lock:
            case = self._get_case_or_raise(case_id)
            current_state = case.status

            if target_state not in self.VALID_TRANSITIONS.get(current_state, set()):
                raise InvalidStateTransitionError(
                    f"Illegal transition: {current_state.value} -> {target_state.value} is not permitted"
                )

            # Enforce RBAC
            if target_state == CaseStatus.CANCELLED and actor_role not in (UserRole.SOC_MANAGER, UserRole.SENIOR_ANALYST):
                raise UnauthorizedActionError("Only SOC Managers or Senior Analysts may cancel a case")

            now_iso = datetime.now(timezone.utc).isoformat()
            prev_evt = case.audit_history[-1]
            evt_id = f"EVT-{case_id}-{len(case.audit_history)+1:03d}"

            evt_hash = self._compute_event_hash(
                prev_hash=prev_evt.event_hash,
                event_id=evt_id,
                case_id=case_id,
                from_state=current_state.value,
                to_state=target_state.value,
                actor_id=actor_id,
                timestamp=now_iso,
            )

            audit_evt = CaseAuditEvent(
                event_id=evt_id,
                case_id=case_id,
                from_state=current_state.value,
                to_state=target_state.value,
                actor_id=actor_id,
                actor_role=actor_role.value,
                timestamp=now_iso,
                reason=reason,
                notes=notes,
                previous_event_hash=prev_evt.event_hash,
                event_hash=evt_hash,
            )

            case.status = target_state
            case.updated_at = now_iso
            case.audit_history.append(audit_evt)
            return case

    def resolve_case(
        self,
        case_id: str,
        resolution_state: CaseStatus,
        actor_id: str,
        actor_role: UserRole,
        confidence: float,
        rationale: str,
        investigated_fraud_scenario: str | None = None,
        override_reason: str | None = None,
    ) -> CaseResponse:
        """Resolve a case with final analyst disposition."""
        if not resolution_state.value.startswith("RESOLVED_"):
            raise ValueError(f"{resolution_state.value} is not a terminal resolution state")

        with self.lock:
            case = self._get_case_or_raise(case_id)
            if case.status not in (CaseStatus.INVESTIGATING, CaseStatus.ESCALATED):
                raise InvalidStateTransitionError(
                    f"Case must be in INVESTIGATING or ESCALATED state to resolve. Current: {case.status.value}"
                )

            # Record disposition payload
            case.analyst_disposition = {
                "resolved_by": actor_id,
                "role": actor_role.value,
                "resolution": resolution_state.value,
                "confidence": confidence,
                "rationale": rationale,
                "investigated_fraud_scenario": investigated_fraud_scenario or "none",
                "override_reason": override_reason,
                "resolved_at": datetime.now(timezone.utc).isoformat(),
            }

            return self.transition_state(
                case_id=case_id,
                target_state=resolution_state,
                actor_id=actor_id,
                actor_role=actor_role,
                reason=f"Resolved as {resolution_state.value}: {rationale}",
                notes=override_reason,
            )

    def get_case(self, case_id: str) -> Optional[CaseResponse]:
        """Retrieve case by ID."""
        with self.lock:
            return self.cases.get(case_id)

    def list_cases(self, status: Optional[CaseStatus] = None) -> List[CaseResponse]:
        """List cases optionally filtered by status."""
        with self.lock:
            all_c = list(self.cases.values())
            if status:
                return [c for c in all_c if c.status == status]
            return all_c

    def _get_case_or_raise(self, case_id: str) -> CaseResponse:
        """Helper to get case or raise KeyError."""
        if case_id not in self.cases:
            raise KeyError(f"Case with ID {case_id} not found")
        return self.cases[case_id]

    def _compute_event_hash(
        self,
        prev_hash: str,
        event_id: str,
        case_id: str,
        from_state: str,
        to_state: str,
        actor_id: str,
        timestamp: str,
    ) -> str:
        """Cryptographic SHA-256 hash chaining."""
        raw = f"{prev_hash}|{event_id}|{case_id}|{from_state}|{to_state}|{actor_id}|{timestamp}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
