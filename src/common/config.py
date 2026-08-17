"""Application configuration via pydantic-settings.

Single source of truth for all config values. Loads from .env file
and environment variables. See .env.example for all supported keys.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Platform-wide settings, loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- PostgreSQL ---
    database_url: str = (
        "postgresql+asyncpg://fraud_user:fraud_pass@localhost:5432/fraud_db"
    )

    # --- Neo4j ---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "fraud_pass"

    # --- Redis ---
    redis_url: str = "redis://:fraud_pass@localhost:6379/0"

    # --- Application ---
    log_level: str = "INFO"
    scoring_timeout_ms: int = 300
    random_seed: int = 42
    api_version: str = "v1"
    cors_origins: str = "*"


# Module-level singleton — import this, don't instantiate Settings() everywhere.
settings = Settings()
