"""Structured JSON logging with correlation-ID support.

Every log entry includes:
- timestamp (ISO 8601)
- level
- module
- correlation_id (when available, for request tracing)
- message

Usage:
    from src.common.logging import get_logger
    logger = get_logger(__name__)
    logger.info("something happened", extra={"correlation_id": "abc-123"})
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone


class _JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        # Attach correlation_id if provided via `extra`
        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id:
            log_entry["correlation_id"] = correlation_id
        # Attach exception info if present
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Return a logger configured with structured JSON output.

    Args:
        name: Logger name (typically ``__name__``).
        level: Override log level. Defaults to ``Settings.log_level``.
    """
    from src.common.config import settings  # deferred to avoid circular import

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JSONFormatter())
        logger.addHandler(handler)
    logger.setLevel(level or settings.log_level)
    return logger
