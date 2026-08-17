"""FastAPI REST API application for Security Operations Center (SOC)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, status

from src.soc.analyst_workbench import AnalystWorkbenchRenderer
from src.soc.case_management import CaseManagementEngine, InvalidStateTransitionError, UnauthorizedActionError
from src.soc.config import SOCConfig
from src.soc.feedback_loop import FeedbackLoopEngine
from src.soc.schemas import (
    AnalystWorkbenchView,
    CaseAssignRequest,
    CaseCreateRequest,
    CaseResolveRequest,
    CaseResponse,
    CaseStatus,
    CaseTransitionRequest,
    SOCMetricsResponse,
)

app = FastAPI(
    title="Fraud Intelligence SOC & Human-in-the-Loop Gateway",
    version="1.0.0",
    description="Operational case management, investigator workbench, and closed-loop feedback engine.",
)

soc_config = SOCConfig()
case_engine = CaseManagementEngine(soc_config)
workbench_renderer = AnalystWorkbenchRenderer()
feedback_engine = FeedbackLoopEngine(soc_config)


@app.post("/v1/soc/cases", response_model=CaseResponse, status_code=status.HTTP_201_CREATED)
async def create_case(request: CaseCreateRequest) -> CaseResponse:
    """Create a new SOC case from a manual review or escalation alert."""
    return case_engine.create_case(request)


@app.get("/v1/soc/cases", response_model=List[CaseResponse])
async def list_cases(status: Optional[CaseStatus] = None) -> List[CaseResponse]:
    """List cases with optional state filtering."""
    return case_engine.list_cases(status=status)


@app.get("/v1/soc/cases/{case_id}", response_model=CaseResponse)
async def get_case(case_id: str) -> CaseResponse:
    """Retrieve full case details by ID."""
    case = case_engine.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return case


@app.get("/v1/soc/cases/{case_id}/workbench", response_model=AnalystWorkbenchView)
async def get_workbench_view(case_id: str) -> AnalystWorkbenchView:
    """Render 4-panel workbench view for fraud investigators."""
    case = case_engine.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return workbench_renderer.render_workbench_view(case)


@app.post("/v1/soc/cases/{case_id}/assign", response_model=CaseResponse)
async def assign_case(case_id: str, request: CaseAssignRequest) -> CaseResponse:
    """Assign or reassign an analyst to a case."""
    try:
        return case_engine.assign_case(
            case_id=case_id,
            analyst_id=request.analyst_id,
            actor_id=request.actor_id,
            actor_role=request.actor_role,
            notes=request.notes,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    except InvalidStateTransitionError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/v1/soc/cases/{case_id}/transition", response_model=CaseResponse)
async def transition_case(case_id: str, request: CaseTransitionRequest) -> CaseResponse:
    """Transition case lifecycle state."""
    try:
        return case_engine.transition_state(
            case_id=case_id,
            target_state=request.target_state,
            actor_id=request.actor_id,
            actor_role=request.actor_role,
            reason=request.reason,
            notes=request.notes,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    except UnauthorizedActionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except InvalidStateTransitionError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/v1/soc/cases/{case_id}/resolve", response_model=CaseResponse)
async def resolve_case(case_id: str, request: CaseResolveRequest) -> CaseResponse:
    """Resolve case with final analyst disposition and ingest label feedback."""
    try:
        resolved_case = case_engine.resolve_case(
            case_id=case_id,
            resolution_state=request.resolution_state,
            actor_id=request.actor_id,
            actor_role=request.actor_role,
            confidence=request.confidence,
            rationale=request.rationale,
            investigated_fraud_scenario=request.investigated_fraud_scenario,
            override_reason=request.override_reason,
        )
        # Ingest into closed-loop feedback storage
        feedback_engine.ingest_case_resolution(resolved_case)
        return resolved_case
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    except InvalidStateTransitionError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/v1/soc/metrics", response_model=SOCMetricsResponse)
async def get_soc_metrics() -> SOCMetricsResponse:
    """Get operational queue and human-in-the-loop performance metrics."""
    all_cases = case_engine.list_cases()
    queued = sum(1 for c in all_cases if c.status == CaseStatus.QUEUED)
    active = sum(1 for c in all_cases if c.status in (CaseStatus.ASSIGNED, CaseStatus.INVESTIGATING, CaseStatus.PENDING_INFORMATION, CaseStatus.ESCALATED))
    resolved = sum(1 for c in all_cases if c.status.value.startswith("RESOLVED_"))

    fb_metrics = feedback_engine.get_metrics()
    rec = feedback_engine.evaluate_retraining_recommendation()

    return SOCMetricsResponse(
        queue_depth=queued,
        active_cases=active,
        resolved_cases_total=resolved,
        sla_breach_count=0,
        mean_time_to_resolution_minutes=4.5,
        model_analyst_agreement_rate=fb_metrics["model_analyst_agreement_rate"],
        analyst_override_rate=fb_metrics["analyst_override_rate"],
        false_positive_rate=fb_metrics["false_positive_rate"],
        retraining_recommendation=rec,
    )
