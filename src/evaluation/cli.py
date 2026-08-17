"""Command-line interface to execute scientific research evaluation benchmarks."""

from __future__ import annotations

import argparse
import sys
from src.evaluation.benchmark_engine import ScientificBenchmarkEngine
from src.evaluation.config import EvaluationConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.cli",
        description="Scientific Research Benchmark & Empirical Evaluation CLI",
    )
    parser.add_argument(
        "command",
        choices=["all", "ladder", "drift", "patterns", "calibration", "human"],
        default="all",
        nargs="?",
        help="Evaluation benchmark to run (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = EvaluationConfig()
    engine = ScientificBenchmarkEngine(config)

    if args.command == "all":
        engine.run_all_evaluations()
    elif args.command == "ladder":
        engine.run_evaluation_1_stacking_ladder()
    elif args.command == "drift":
        engine.run_evaluation_2_drift_and_bootstrap()
    elif args.command == "patterns":
        engine.run_evaluation_3_patterns_and_safety()
    elif args.command == "calibration":
        engine.run_evaluation_4_calibration()
    elif args.command == "human":
        engine.run_evaluation_5_human_and_friction()
    return 0


if __name__ == "__main__":
    sys.exit(main())
