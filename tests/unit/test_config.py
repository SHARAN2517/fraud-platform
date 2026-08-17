"""Tests for src.common.config — Settings loading and defaults."""

import os


def test_settings_loads_with_defaults():
    """Settings should instantiate with sane defaults even without .env."""
    # Unset any env vars that might interfere
    env_backup = {}
    for key in ("DATABASE_URL", "NEO4J_URI", "REDIS_URL"):
        if key in os.environ:
            env_backup[key] = os.environ.pop(key)

    try:
        from src.common.config import Settings

        s = Settings()
        assert "postgresql" in s.database_url
        assert s.log_level == "INFO"
        assert s.random_seed == 42
        assert s.scoring_timeout_ms == 300
        assert s.api_version == "v1"
    finally:
        os.environ.update(env_backup)


def test_settings_overrides_from_env(monkeypatch):
    """Settings should pick up overrides from environment variables."""
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("RANDOM_SEED", "99")

    from src.common.config import Settings

    s = Settings()
    assert s.log_level == "DEBUG"
    assert s.random_seed == 99
