"""Metrics and latency telemetry collector for real-time serving."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List
import numpy as np


class TelemetryCollector:
    """Thread-safe latency and operational metrics collector."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.start_time = time.time()
        self.latencies_ms: List[float] = []
        self.requests_total = 0
        self.requests_success = 0
        self.requests_degraded = 0
        self.requests_failed = 0
        self.idempotent_replays = 0
        self.timeouts_total = 0

    def record_request(
        self,
        latency_ms: float,
        is_success: bool = True,
        is_degraded: bool = False,
        is_idempotent: bool = False,
        is_timeout: bool = False,
    ) -> None:
        """Record completed request telemetry."""
        with self.lock:
            self.requests_total += 1
            if is_success: self.requests_success += 1
            else: self.requests_failed += 1
            if is_degraded: self.requests_degraded += 1
            if is_idempotent: self.idempotent_replays += 1
            if is_timeout: self.timeouts_total += 1
            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 10000:
                self.latencies_ms = self.latencies_ms[-5000:]

    def get_metrics(self) -> Dict[str, Any]:
        """Compute latency percentiles and aggregate operational metrics."""
        with self.lock:
            uptime = time.time() - self.start_time
            lats = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])

            p50 = float(np.percentile(lats, 50))
            p90 = float(np.percentile(lats, 90))
            p95 = float(np.percentile(lats, 95))
            p99 = float(np.percentile(lats, 99))
            p99_9 = float(np.percentile(lats, 99.9))

            return {
                "uptime_seconds": round(uptime, 2),
                "requests_total": self.requests_total,
                "requests_success": self.requests_success,
                "requests_degraded": self.requests_degraded,
                "requests_failed": self.requests_failed,
                "idempotent_replays": self.idempotent_replays,
                "timeouts_total": self.timeouts_total,
                "latency_p50_ms": round(p50, 2),
                "latency_p90_ms": round(p90, 2),
                "latency_p95_ms": round(p95, 2),
                "latency_p99_ms": round(p99, 2),
                "latency_p99_9_ms": round(p99_9, 2),
            }
