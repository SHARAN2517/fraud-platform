"""FastAPI application factory with lifespan management.

Provides:
- Health check endpoint at /health
- API versioning prefix at /api/v1
- CORS middleware (permissive for development)
- Startup/shutdown hooks for database connections
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.common.config import settings
from src.common.db import close_neo4j, close_pg, close_redis
from src.common.logging import get_logger
from src.common.schemas import HealthResponse

logger = get_logger(__name__)

_APP_VERSION = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage startup and shutdown of external connections."""
    logger.info("Starting Fraud Detection Platform API")
    yield
    logger.info("Shutting down — closing database connections")
    await close_pg()
    close_neo4j()
    await close_redis()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Fraud Detection & SOC Intelligence Platform",
        description=(
            "Adaptive graph-based e-commerce fraud detection with "
            "layered risk scoring and SOC investigation tooling."
        ),
        version=_APP_VERSION,
        lifespan=lifespan,
    )

    # CORS — permissive for local development; lock down in production.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins.split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Health check (outside versioned prefix) ---
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=_APP_VERSION,
            api_version=settings.api_version,
        )

    # TODO (Phase 9-10): Register versioned API routers here.
    # from src.api.v1 import router as v1_router
    # app.include_router(v1_router, prefix=f"/api/{settings.api_version}")

    return app


# Entry point for `uvicorn src.api.app:app`
app = create_app()
