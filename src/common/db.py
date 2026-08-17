"""Database client factories for PostgreSQL, Neo4j, and Redis.

Provides async-ready singletons managed via the FastAPI lifespan.
Do not instantiate these directly — use the factory functions and
close connections via the corresponding shutdown helpers.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.common.config import settings

# ---------------------------------------------------------------------------
# PostgreSQL (SQLAlchemy async)
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_pg_engine() -> AsyncEngine:
    """Return (and lazily create) the async SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.database_url,
            echo=False,
            pool_size=5,
            max_overflow=10,
        )
    return _engine


def get_pg_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return (and lazily create) the async session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_pg_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


@asynccontextmanager
async def get_pg_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async session and ensure it is closed afterward."""
    factory = get_pg_session_factory()
    async with factory() as session:
        yield session


async def close_pg() -> None:
    """Dispose of the engine's connection pool."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


# ---------------------------------------------------------------------------
# Neo4j
# ---------------------------------------------------------------------------

_neo4j_driver = None


def get_neo4j_driver():
    """Return (and lazily create) the Neo4j driver.

    Returns a ``neo4j.Driver`` instance. Import is deferred so the
    platform can start without Neo4j installed (e.g., for unit tests).
    """
    global _neo4j_driver
    if _neo4j_driver is None:
        import neo4j  # deferred import

        _neo4j_driver = neo4j.GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _neo4j_driver


def close_neo4j() -> None:
    """Close the Neo4j driver."""
    global _neo4j_driver
    if _neo4j_driver is not None:
        _neo4j_driver.close()
        _neo4j_driver = None


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------

_redis_client = None


def get_redis_client():
    """Return (and lazily create) an async Redis client.

    Returns a ``redis.asyncio.Redis`` instance. Import is deferred so
    the platform can start without Redis installed (e.g., for unit tests).
    """
    global _redis_client
    if _redis_client is None:
        import redis.asyncio as aioredis  # deferred import

        _redis_client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
        )
    return _redis_client


async def close_redis() -> None:
    """Close the Redis client."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.close()
        _redis_client = None
