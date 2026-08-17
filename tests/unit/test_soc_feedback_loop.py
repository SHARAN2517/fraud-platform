"""Unit tests for closed-loop label feedback ingestion and retraining triggers."""

import pytest
from src.soc.case_management import CaseManagementEngine
from src.soc.config import SOCConfig
from src.soc.feedback_loop import FeedbackLoopEngine
from src.soc.schemas import (
    CaseCreateRequest,
    CaseStatus,
    ImmutableEvidenceSnapshot,
    UserRole,
)


def _make_snapshot(txn_id: str, risk: float, action: str) -> ImmutableEvidenceSnapshot:
    return ImmutableEvidenceSnapshot(
        transaction_id=txn_id,
        account_id="ACC-001",
        timestamp="2025-01-01T12:00:00Z",
        amount=250.0,
        risk_score=risk,
        decision_action=action,
        signal_status="FULL",
        reason_codes=["RC-TXN-001"],
        modality_probabilities={"p4": 0.8},
        provenance_hash="prov-hash-123",
        dossier_hash="dossier-hash-123",
        masked_card_token="PT-***-111",
        masked_ip="192.168.***.***",
    )


def test_feedback_ingestion_and_agreement_calculation(tmp_path):
    """Verify feedback loop records analyst dispositions and computes agreement rates."""
    cfg = SOCConfig()
    cfg.feedback.feedback_dir = str(tmp_path / "feedback")
    fb_engine = FeedbackLoopEngine(cfg)
    case_engine = CaseManagementEngine(cfg)

    # 1. Ingest Case 1: Model said Review (Fraud), Analyst confirmed Fraud -> Agreement
    req1 = CaseCreateRequest(
        transaction_id="TXN-FB-1",
        account_id="ACC-001",
        amount=100.0,
        timestamp="2025-01-01T12:00:00Z",
        risk_score=700.0,
        decision_action="MANUAL_REVIEW",
        evidence_snapshot=_make_snapshot("TXN-FB-1", 700.0, "MANUAL_REVIEW"),
    )
    c1 = case_engine.create_case(req1)
    c1 = case_engine.assign_case(c1.case_id, "analyst-1", "lead-1")
    c1 = case_engine.transition_state(c1.case_id, CaseStatus.INVESTIGATING, "analyst-1", UserRole.ANALYST, "review")
    c1 = case_engine.resolve_case(c1.case_id, CaseStatus.RESOLVED_CONFIRMED_FRAUD, "analyst-1", UserRole.ANALYST, 0.9, "confirmed")
    fb_engine.ingest_case_resolution(c1)

    # 2. Ingest Case 2: Model said Review (Fraud), Analyst said False Positive -> Override
    req2 = CaseCreateRequest(
        transaction_id="TXN-FB-2",
        account_id="ACC-002",
        amount=50.0,
        timestamp="2025-01-01T12:30:00Z",
        risk_score=650.0,
        decision_action="MANUAL_REVIEW",
        evidence_snapshot=_make_snapshot("TXN-FB-2", 650.0, "MANUAL_REVIEW"),
    )
    c2 = case_engine.create_case(req2)
    c2 = case_engine.assign_case(c2.case_id, "analyst-1", "lead-1")
    c2 = case_engine.transition_state(c2.case_id, CaseStatus.INVESTIGATING, "analyst-1", UserRole.ANALYST, "review")
    c2 = case_engine.resolve_case(c2.case_id, CaseStatus.RESOLVED_FALSE_POSITIVE, "analyst-1", UserRole.ANALYST, 0.85, "legitimate purchase", override_reason="Customer verified by phone")
    fb_engine.ingest_case_resolution(c2)

    metrics = fb_engine.get_metrics()
    assert metrics["model_analyst_agreement_rate"] == 0.50
    assert metrics["analyst_override_rate"] == 0.50
    assert metrics["false_positive_rate"] == 0.50

    # Retraining trigger check (FP rate 50% > 15% threshold)
    rec = fb_engine.evaluate_retraining_recommendation()
    assert rec is not None
    assert rec.recommended_action == "RECOMMEND_OFFLINE_RETRAINING"
