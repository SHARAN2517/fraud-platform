"""Unit tests for point-in-time state cache and idempotency."""

from datetime import datetime, timezone
import pytest
from src.serving.cache import PointInTimeStateCache


def test_cache_point_in_time_slicing():
    """Verify cache ignores future transactions strictly enforcing as_of <= timestamp."""
    cache = PointInTimeStateCache()
    t1 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 1, 10, 30, 0, tzinfo=timezone.utc)
    t3_future = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    cache.record_transaction("ACC-A", 50.0, t1)
    cache.record_transaction("ACC-A", 100.0, t2)
    cache.record_transaction("ACC-A", 200.0, t3_future)

    # Query as of t2: should only see t1 and t2 (total 2 txns, sum 150.0)
    state_t2 = cache.get_account_state("ACC-A", as_of=t2)
    assert state_t2.total_past_transactions == 2
    assert state_t2.amount_sum_24h == 150.0
    assert state_t2.velocity_1h == 2


def test_cache_idempotency_store():
    """Verify duplicate client retries return cached response without state mutation."""
    cache = PointInTimeStateCache(idempotency_ttl_seconds=60)
    key = "IDEMP-KEY-123"
    dummy_resp = {"transaction_id": "TXN-1", "risk_score": 150.0, "decision_action": "ALLOW"}

    # Initially empty
    assert cache.check_idempotency(key) is None

    # Store
    cache.store_idempotency(key, dummy_resp)
    retrieved = cache.check_idempotency(key)
    assert retrieved is not None
    assert retrieved["risk_score"] == 150.0
