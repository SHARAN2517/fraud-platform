"""FastAPI application for real-time fraud detection serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict
from fastapi import FastAPI, HTTPException, status

from src.serving.config import ServingConfig
from src.serving.schemas import (
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)
from src.serving.service import RealTimeServingCoordinator

coordinator: RealTimeServingCoordinator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global coordinator
    config = ServingConfig()
    coordinator = RealTimeServingCoordinator(config)
    yield
    coordinator = None


app = FastAPI(
    title="Fraud Intelligence Real-Time Serving API",
    version="1.0.0",
    description="Low-latency point-in-time fraud scoring and explainability gateway.",
    lifespan=lifespan,
)


def get_coordinator() -> RealTimeServingCoordinator:
    """Dependency helper to get initialized coordinator."""
    global coordinator
    if coordinator is None:
        coordinator = RealTimeServingCoordinator(ServingConfig())
    return coordinator


@app.post("/v1/risk/score", response_model=ScoreResponse, status_code=status.HTTP_200_OK)
async def score_transaction(request: ScoreRequest) -> ScoreResponse:
    """Evaluate real-time transaction fraud risk synchronously."""
    try:
        coord = get_coordinator()
        return coord.score_transaction(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")


@app.post("/v1/risk/explain", response_model=ExplainResponse, status_code=status.HTTP_200_OK)
async def explain_transaction(request: ExplainRequest) -> ExplainResponse:
    """Retrieve full investigation explanation for a transaction."""
    try:
        coord = get_coordinator()
        return coord.explain_transaction(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation error: {str(e)}")


shadow_manager = None


def get_shadow_manager():
    """Dependency helper to get initialized ShadowModeManager."""
    global shadow_manager
    if shadow_manager is None:
        from src.serving.shadow import ShadowModeManager
        coord = get_coordinator()
        shadow_manager = ShadowModeManager(coord)
    return shadow_manager


@app.post("/v1/risk/shadow/eval", status_code=status.HTTP_200_OK)
async def evaluate_shadow_transaction(request: ScoreRequest) -> Dict[str, Any]:
    """Evaluate a transaction in staging shadow mode without affecting legacy decision."""
    mgr = get_shadow_manager()
    customer_decision, record = mgr.evaluate(request.transaction)
    return {
        "customer_decision": customer_decision,
        "shadow_telemetry": record.to_dict(),
    }


@app.get("/v1/risk/shadow/status")
async def get_shadow_status() -> Dict[str, Any]:
    """Retrieve Staging Shadow Mode status and divergence metrics."""
    mgr = get_shadow_manager()
    return mgr.get_status_summary()


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health and model readiness."""
    coord = get_coordinator()
    return coord.get_health()


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Retrieve operational latency and request telemetry."""
    coord = get_coordinator()
    return coord.get_metrics()

