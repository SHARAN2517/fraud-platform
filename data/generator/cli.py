"""Command-line interface for the synthetic fraud simulation generator.

Usage:
    python -m data.generator.cli --help
    python -m data.generator.cli --seed 42 --customers 1000 --transactions 5000 --days 90 --fraud-ratio 0.05
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from data.generator.config import GeneratorConfig
from data.generator.orchestrator import SimulationOrchestrator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m data.generator.cli",
        description="Synthetic E-Commerce Behavior & Fraud Simulation Engine",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for deterministic reproducibility (default: 42)",
    )
    parser.add_argument(
        "--customers", type=int, default=1000,
        help="Number of synthetic customers to generate (default: 1000)",
    )
    parser.add_argument(
        "--transactions", type=int, default=5000,
        help="Target number of transactions (default: 5000)",
    )
    parser.add_argument(
        "--days", type=int, default=90,
        help="Simulation duration in days (default: 90)",
    )
    parser.add_argument(
        "--fraud-ratio", "--fraud-rate", type=float, default=0.05,
        dest="fraud_rate",
        help="Fraction of transactions that are fraudulent (default: 0.05)",
    )
    parser.add_argument(
        "--merchants", type=int, default=50,
        help="Number of merchants to generate (default: 50)",
    )
    parser.add_argument(
        "--output", type=str, default="data/datasets",
        help="Base output directory (default: data/datasets)",
    )
    parser.add_argument(
        "--name", type=str, default="default",
        help="Dataset name subdirectory (default: default)",
    )
    parser.add_argument(
        "--no-export", action="store_true",
        help="Run simulation and validation only without exporting files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=" * 70)
    print("FRAUD DETECTION PLATFORM - SYNTHETIC DATA GENERATOR (PHASE 2)")
    print("=" * 70)
    print(f"Seed:              {args.seed}")
    print(f"Customers:         {args.customers}")
    print(f"Target Txns:       {args.transactions}")
    print(f"Simulation Days:   {args.days}")
    print(f"Target Fraud Rate: {args.fraud_rate * 100:.1f}%")
    print(f"Output Directory:  {Path(args.output) / args.name}")
    print("-" * 70)

    config = GeneratorConfig(
        n_customers=args.customers,
        n_transactions=args.transactions,
        simulation_days=args.days,
        fraud_rate=args.fraud_rate,
        n_merchants=args.merchants,
        random_seed=args.seed,
        output_dir=args.output,
        dataset_name=args.name,
    )

    t0 = time.time()
    orchestrator = SimulationOrchestrator(config)
    dataset, report, summary = orchestrator.run(export=not args.no_export, output_dir=args.output)
    elapsed = time.time() - t0

    print("\n[OK] SIMULATION COMPLETE")
    print(f"Elapsed Time:      {elapsed:.2f}s")
    print(f"Customers:         {len(dataset.customers)}")
    print(f"Accounts:          {len(dataset.accounts)}")
    print(f"Devices:           {len(dataset.devices)}")
    print(f"Sessions:          {len(dataset.sessions)}")
    print(f"Events:            {len(dataset.events)}")
    print(f"Transactions:      {len(dataset.transactions)}")

    fraud_txns = sum(1 for l in dataset.labels if l.fraud_label)
    actual_rate = (fraud_txns / len(dataset.transactions)) if dataset.transactions else 0
    print(f"Fraud Txns:        {fraud_txns} ({actual_rate * 100:.2f}%)")

    print("\nVALIDATION REPORT:")
    print(f"Validation Status: {'PASS' if report.is_valid else 'FAIL'}")
    print(f"Total Checks:      {report.total_checks}")
    print(f"Errors:            {len(report.errors)}")
    print(f"Warnings:          {len(report.warnings)}")

    if report.errors:
        print("\nVALIDATION ERRORS:")
        for err in report.errors[:5]:
            print(f"  - [{err.category}] {err.message}")

    if not args.no_export:
        out_path = Path(args.output) / args.name
        print(f"\nDataset successfully exported to: {out_path}")
        print("  |-- sql/       (13 PostgreSQL-matching CSVs)")
        print("  |-- graph/     (nodes.csv, relationships.csv)")
        print("  |-- auxiliary/ (products.csv, events.csv, ground_truth.csv, splits.csv)")
        print("  `-- dataset_summary.json")

    print("=" * 70)
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
