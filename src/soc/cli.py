"""Command-line interface for SOC analyst workbench and case reviews."""

from __future__ import annotations

import argparse
import sys
from typing import List

from src.soc.analyst_workbench import AnalystWorkbenchRenderer
from src.soc.case_management import CaseManagementEngine
from src.soc.config import SOCConfig
from src.soc.feedback_loop import FeedbackLoopEngine
from src.soc.schemas import (
    CaseCreateRequest,
    CasePriority,
    CaseResolveRequest,
    CaseStatus,
    ImmutableEvidenceSnapshot,
    UserRole,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.soc.cli",
        description="Phase 11 SOC & Human-in-the-Loop CLI Workbench",
    )
    parser.add_argument(
        "command",
        choices=["demo", "list", "metrics", "serve"],
        default="demo",
        nargs="?",
        help="Command to run (default: demo)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port for SOC API server (default: 8001)",
    )
    return parser.parse_args(argv)


def run_soc_demo() -> int:
    """Run an interactive demonstration of the end-to-end SOC workflow."""
    print("=" * 90)
    print("FRAUD DETECTION PLATFORM — SOC & HUMAN-IN-THE-LOOP WORKBENCH (PHASE 11)")
    print("=" * 90)

    config = SOCConfig()
    engine = CaseManagementEngine(config)
    renderer = AnalystWorkbenchRenderer()
    feedback = FeedbackLoopEngine(config)

    # 1. Create simulated case from Phase 10 review alert
    print("\n[Step 1] Ingesting Review Alert into SOC Queue...")
    snap = ImmutableEvidenceSnapshot(
        transaction_id="TXN-004217",
        account_id="ACC-000881",
        timestamp="2025-03-09T14:45:00Z",
        amount=650.00,
        risk_score=785.0,
        decision_action="MANUAL_REVIEW",
        signal_status="FULL",
        reason_codes=["RC-VELOCITY-002", "RC-GRAPH-004"],
        modality_probabilities={"p4_xgb": 0.88, "p5_behav_if": 0.72, "p6_graph_if": 0.81, "p7_gnn": 0.25},
        provenance_hash="c35458a63d8dd37c43d53035bc24af1270c085cf581194e39419a5cff6ba03fb",
        dossier_hash="sha256:d89a71f02c",
        masked_card_token="PT-***-9921",
        masked_ip="192.168.***.***",
    )

    req = CaseCreateRequest(
        transaction_id="TXN-004217",
        account_id="ACC-000881",
        amount=650.00,
        timestamp="2025-03-09T14:45:00Z",
        risk_score=785.0,
        decision_action="MANUAL_REVIEW",
        priority=CasePriority.CRITICAL,
        evidence_snapshot=snap,
    )
    case = engine.create_case(req)
    print(f"  • Created Case: {case.case_id} [Status: {case.status.value}, Priority: {case.priority.value}]")

    # 2. Assign case to analyst
    print("\n[Step 2] Assigning Case to Senior Analyst 'analyst-17'...")
    case = engine.assign_case(case.case_id, analyst_id="analyst-17", actor_id="lead-01", actor_role=UserRole.SOC_MANAGER)
    print(f"  • Case {case.case_id} assigned to: {case.assigned_analyst_id}")

    # 3. Transition to Investigating
    print("\n[Step 3] Analyst Opens Investigation...")
    case = engine.transition_state(case.case_id, target_state=CaseStatus.INVESTIGATING, actor_id="analyst-17", actor_role=UserRole.ANALYST, reason="Starting manual evidence review")

    # 4. Render 4-Panel Workbench View
    wb = renderer.render_workbench_view(case)
    print("\n" + "=" * 90)
    print(f"ANALYST WORKBENCH VIEW — {wb.case_id} ({wb.transaction_id})")
    print("=" * 90)
    print(f"Panel A [Decision]:     Risk Score: {wb.panel_a_decision['risk_score']:.0f}/1000 | Action: {wb.panel_a_decision['decision_action']}")
    print(f"Panel B [Why]:          Reason Codes: {wb.panel_b_attributions['reason_codes']}")
    print(f"Panel C [Timeline]:     Recent Steps: {[e['event'] for e in wb.panel_c_timeline]}")
    print(f"Panel D [Graph]:        Cluster Type: {wb.panel_d_graph['cluster_type']} (Token: {wb.panel_d_graph['masked_card_token']})")
    print(f"Audit Integrity:        Cryptographic Chain Valid: {wb.audit_chain_valid}")

    # 5. Resolve case as CONFIRMED_FRAUD
    print("\n[Step 4] Submitting Final Disposition (CONFIRMED_FRAUD)...")
    resolved_case = engine.resolve_case(
        case_id=case.case_id,
        resolution_state=CaseStatus.RESOLVED_CONFIRMED_FRAUD,
        actor_id="analyst-17",
        actor_role=UserRole.SENIOR_ANALYST,
        confidence=0.95,
        rationale="Confirmed emulator burst matching ATO scenario",
        investigated_fraud_scenario="account_takeover",
    )
    rec = feedback.ingest_case_resolution(resolved_case)
    print(f"  • Case {resolved_case.case_id} resolved as: {resolved_case.status.value}")
    print(f"  • Label record stored with hash: {rec['record_hash'][:16]}...")

    # 6. Retrieve metrics
    m = feedback.get_metrics()
    print("\n[Step 5] Closed-Loop Feedback Metrics:")
    print(f"  • Model-Analyst Agreement Rate: {m['model_analyst_agreement_rate']:.1%}")
    print(f"  • Analyst Override Rate:        {m['analyst_override_rate']:.1%}")
    print("=" * 90)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "demo":
        return run_soc_demo()
    elif args.command == "serve":
        import uvicorn
        print(f"Starting SOC API server on port {args.port}...")
        uvicorn.run("src.soc.api:app", host="0.0.0.0", port=args.port, reload=False)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
