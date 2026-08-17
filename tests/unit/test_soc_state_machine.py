"""Unit tests for Phase 11 SOC state machine and cryptographic audit chaining."""

import pytest
from src.soc.analyst_workbench import AnalystWorkbenchRenderer
from src.soc.case_management import CaseManagementEngine, InvalidStateTransitionError, UnauthorizedActionError
from src.soc.schemas import (
    CaseCreateRequest,
    CasePriority,
    CaseStatus,
    ImmutableEvidenceSnapshot,
    UserRole,
)


def _make_dummy_snapshot(txn_id: str = "TXN-TEST-1") -> ImmutableEvidenceSnapshot:
    return ImmutableEvidenceSnapshot(
        transaction_id=txn_id,
        account_id="ACC-001",
        timestamp="2025-01-01T12:00:00Z",
        amount=250.0,
        risk_score=750.0,
        decision_action="MANUAL_REVIEW",
        signal_status="FULL",
        reason_codes=["RC-TXN-001"],
        modality_probabilities={"p4": 0.8},
        provenance_hash="prov-hash-123",
        dossier_hash="dossier-hash-123",
        masked_card_token="PT-***-111",
        masked_ip="192.168.***.***",
    )


def test_case_state_machine_valid_lifecycle():
    """Verify valid transition path: QUEUED -> ASSIGNED -> INVESTIGATING -> RESOLVED_CONFIRMED_FRAUD."""
    engine = CaseManagementEngine()
    req = CaseCreateRequest(
        transaction_id="TXN-LIFECYCLE-1",
        account_id="ACC-001",
        amount=250.0,
        timestamp="2025-01-01T12:00:00Z",
        risk_score=750.0,
        decision_action="MANUAL_REVIEW",
        priority=CasePriority.HIGH,
        evidence_snapshot=_make_dummy_snapshot("TXN-LIFECYCLE-1"),
    )

    case = engine.create_case(req)
    assert case.status == CaseStatus.QUEUED
    assert len(case.audit_history) == 1

    # Assign
    case = engine.assign_case(case.case_id, analyst_id="analyst-1", actor_id="lead-1", actor_role=UserRole.SOC_MANAGER)
    assert case.status == CaseStatus.ASSIGNED
    assert case.assigned_analyst_id == "analyst-1"

    # Investigate
    case = engine.transition_state(case.case_id, target_state=CaseStatus.INVESTIGATING, actor_id="analyst-1", actor_role=UserRole.ANALYST, reason="Starting review")
    assert case.status == CaseStatus.INVESTIGATING

    # Resolve
    case = engine.resolve_case(
        case.case_id,
        resolution_state=CaseStatus.RESOLVED_CONFIRMED_FRAUD,
        actor_id="analyst-1",
        actor_role=UserRole.ANALYST,
        confidence=0.9,
        rationale="Clear ATO signature",
    )
    assert case.status == CaseStatus.RESOLVED_CONFIRMED_FRAUD
    assert len(case.audit_history) == 4


def test_case_state_machine_rejects_invalid_transitions():
    """Verify state machine strictly rejects illegal shortcuts (e.g. QUEUED -> RESOLVED)."""
    engine = CaseManagementEngine()
    req = CaseCreateRequest(
        transaction_id="TXN-INVALID-1",
        account_id="ACC-001",
        amount=250.0,
        timestamp="2025-01-01T12:00:00Z",
        risk_score=750.0,
        decision_action="MANUAL_REVIEW",
        evidence_snapshot=_make_dummy_snapshot("TXN-INVALID-1"),
    )
    case = engine.create_case(req)

    with pytest.raises(InvalidStateTransitionError):
        engine.resolve_case(
            case.case_id,
            resolution_state=CaseStatus.RESOLVED_CONFIRMED_FRAUD,
            actor_id="analyst-1",
            actor_role=UserRole.ANALYST,
            confidence=0.9,
            rationale="Illegal jump",
        )


def test_cryptographic_audit_chain_integrity():
    """Verify that audit history maintains mathematical SHA-256 chaining."""
    engine = CaseManagementEngine()
    renderer = AnalystWorkbenchRenderer()

    req = CaseCreateRequest(
        transaction_id="TXN-CHAIN-1",
        account_id="ACC-001",
        amount=250.0,
        timestamp="2025-01-01T12:00:00Z",
        risk_score=750.0,
        decision_action="MANUAL_REVIEW",
        evidence_snapshot=_make_dummy_snapshot("TXN-CHAIN-1"),
    )
    case = engine.create_case(req)
    case = engine.assign_case(case.case_id, analyst_id="analyst-1", actor_id="lead-1")
    case = engine.transition_state(case.case_id, target_state=CaseStatus.INVESTIGATING, actor_id="analyst-1", actor_role=UserRole.ANALYST, reason="review")

    wb = renderer.render_workbench_view(case)
    assert wb.audit_chain_valid is True

    # Tamper with an event hash and verify detection
    case.audit_history[1].event_hash = "tampered_hash_value"
    wb_tampered = renderer.render_workbench_view(case)
    assert wb_tampered.audit_chain_valid is False
