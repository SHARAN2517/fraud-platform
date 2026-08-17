"""Command-line interface for running and benchmarking the serving gateway."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from src.serving.config import ServingConfig
from src.serving.schemas import ScoreRequest, TransactionPayload
from src.serving.service import RealTimeServingCoordinator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.serving.cli",
        description="Phase 10/12 Real-Time Serving and Staging Shadow Architecture CLI",
    )
    parser.add_argument(
        "command",
        choices=[
            "serve",
            "benchmark",
            "health",
            "shadow-start",
            "shadow-stream",
            "shadow-status",
            "shadow-report",
        ],
        default="benchmark",
        nargs="?",
        help="Command to run (default: benchmark)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for uvicorn server (default: 8000)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host binding (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--requests",
        "--count",
        dest="requests",
        type=int,
        default=100,
        help="Number of benchmark or stream requests (default: 100)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Concurrency level for streaming (default: 10)",
    )
    return parser.parse_args(argv)


def run_benchmark(requests_count: int = 100) -> int:
    """Run simulated concurrent transaction scoring and measure latency percentiles."""
    print("=" * 90)
    print("FRAUD DETECTION PLATFORM — REAL-TIME SERVING BENCHMARK (PHASE 10)")
    print("=" * 90)
    config = ServingConfig()
    coordinator = RealTimeServingCoordinator(config)

    print(f"Executing {requests_count} simulated live scoring requests...")
    latencies: list[float] = []

    t0 = time.time()
    for i in range(requests_count):
        req = ScoreRequest(
            transaction=TransactionPayload(
                transaction_id=f"TXN-BENCH-{i:04d}",
                account_id=f"ACC-{(i % 20):04d}",
                amount=float(25.0 + (i % 15) * 10.0),
                timestamp="2025-03-09T14:30:00Z",
                device_id=f"DEV-{(i % 10):03d}",
                shipping_address_id=f"ADDR-{(i % 15):03d}",
                is_emulator=(i % 25 == 0),
                is_freight_forwarder=(i % 30 == 0),
            ),
            request_id=f"REQ-{i:05d}",
            idempotency_key=f"IDEMP-{i:05d}",
        )

        resp = coordinator.score_transaction(req)
        latencies.append(resp.latency_breakdown.total_latency_ms)

    elapsed = time.time() - t0
    lats = np.array(latencies)

    print("\n" + "=" * 90)
    print("MEASURED LATENCY PERCENTILE BENCHMARK RESULTS")
    print("=" * 90)
    print(f"Total Requests Processed:  {len(latencies)}")
    print(f"Total Wall Time:           {elapsed:.2f} s ({len(latencies)/elapsed:.1f} req/s)")
    print(f"P50 Latency (Median):      {np.percentile(lats, 50):.2f} ms")
    print(f"P90 Latency:               {np.percentile(lats, 90):.2f} ms")
    print(f"P95 Latency:               {np.percentile(lats, 95):.2f} ms")
    print(f"P99 Latency (SLO Target):  {np.percentile(lats, 99):.2f} ms (< 50.0 ms)")
    print(f"P99.9 Latency:             {np.percentile(lats, 99.9):.2f} ms")
    print(f"Min Latency:               {np.min(lats):.2f} ms")
    print(f"Max Latency:               {np.max(lats):.2f} ms")

    manifest = coordinator.manifest_engine.get_manifest()
    print(f"\nProvenance Manifest Hash:  {manifest.provenance_hash}")
    print("=" * 90)
    return 0


def run_shadow_stream(count: int = 500, concurrency: int = 10) -> int:
    """Stream obfuscated transactions through the Staging Shadow Mode manager."""
    from src.serving.shadow import ShadowModeManager
    from src.serving.shadow_monitor import ShadowTelemetryMonitor
    from src.serving.shadow_traffic_stream import ObfuscatedTrafficStreamSimulator

    print("=" * 90)
    print("STAGING SHADOW MODE — LIVE OBFUSCATED TRAFFIC STREAM")
    print("=" * 90)
    print(f"Streaming Count: {count} transactions | Concurrency: {concurrency}")

    config = ServingConfig()
    coordinator = RealTimeServingCoordinator(config)
    shadow_mgr = ShadowModeManager(coordinator=coordinator, config=config)
    sim = ObfuscatedTrafficStreamSimulator(seed=42)

    # Evaluation metadata container (kept strictly external to transactions)
    eval_metas: list[dict] = []

    def _eval_worker(tx_pair):
        tx, meta = tx_pair
        eval_metas.append(
            {
                "transaction_id": meta.transaction_id,
                "scenario_class": meta.scenario_class,
                "is_ground_truth_fraud": meta.is_ground_truth_fraud,
                "is_benign_sharing": meta.is_benign_sharing,
            }
        )
        return shadow_mgr.evaluate(tx)

    t0 = time.time()
    pairs = [sim.generate_transaction(i) for i in range(1, count + 1)]

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_eval_worker, p) for p in pairs]
        for f in concurrent.futures.as_completed(futures):
            f.result()

    elapsed = time.time() - t0
    status = shadow_mgr.get_status_summary()

    print("\n" + "=" * 90)
    print("STAGING SHADOW STREAM EXECUTION SUMMARY")
    print("=" * 90)
    print(f"Total Streamed Requests:   {count}")
    print(f"Wall Execution Time:       {elapsed:.2f} s ({count/elapsed:.1f} req/s)")
    print(f"Errors / Timeouts:         {status['errors']}")
    print(f"P50 Latency:               {status['p50_latency_ms']:.2f} ms")
    print(f"P95 Latency:               {status['p95_latency_ms']:.2f} ms")
    print(f"P99 Latency:               {status['p99_latency_ms']:.2f} ms (Target < 50.0 ms)")
    print(f"Policy Divergence Rate:    {status['divergence_rate']*100:.2f}%")
    print(f"SOC Escalation Rate:       {status['soc_escalation_rate']*100:.2f}%")

    print("\nGenerating Shadow Telemetry Report...")
    monitor = ShadowTelemetryMonitor()
    monitor.generate_report(external_metadata=eval_metas)
    print("[Report Generated] -> docs/shadow-mode-evaluation.md & models/research_evaluation/shadow_mode_report.json")
    print("=" * 90)
    return 0


def run_shadow_status() -> int:
    """Print current staging shadow mode status and telemetry metrics."""
    from src.serving.shadow import ShadowModeManager
    mgr = ShadowModeManager()
    st = mgr.get_status_summary()
    print("=" * 60)
    print("STAGING SHADOW MODE STATUS")
    print("=" * 60)
    print(f"Status:             {st['status']}")
    print(f"Total Evaluated:    {st['total_evaluated']}")
    print(f"Errors:             {st['errors']}")
    print(f"P99 Latency:        {st['p99_latency_ms']:.2f} ms")
    print(f"Divergence Rate:    {st['divergence_rate']*100:.2f}%")
    print(f"SOC Escalation Rate:{st['soc_escalation_rate']*100:.2f}%")
    print("=" * 60)
    return 0


def run_shadow_report() -> int:
    """Generate shadow mode evaluation report from telemetry records."""
    from src.serving.shadow_monitor import ShadowTelemetryMonitor
    monitor = ShadowTelemetryMonitor()
    rep = monitor.generate_report()
    print(f"Report generated for {rep.get('total_transactions_evaluated', 0)} shadow records.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.command == "benchmark":
        return run_benchmark(args.requests)
    elif args.command == "health":
        coord = RealTimeServingCoordinator()
        health = coord.get_health()
        print(
            f"Status: {health.status} | Service: {health.service_name} v{health.service_version} | Hash: {health.provenance_hash}"
        )
        return 0
    elif args.command in ("serve", "shadow-start"):
        import uvicorn

        print(f"Starting Uvicorn ASGI Server on {args.host}:{args.port}...")
        uvicorn.run("src.serving.api:app", host=args.host, port=args.port, reload=False)
        return 0
    elif args.command == "shadow-stream":
        return run_shadow_stream(count=args.requests, concurrency=args.concurrency)
    elif args.command == "shadow-status":
        return run_shadow_status()
    elif args.command == "shadow-report":
        return run_shadow_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())



if __name__ == "__main__":
    sys.exit(main())
