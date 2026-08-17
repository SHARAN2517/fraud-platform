"""Command-line interface for Phase 4 Transaction Machine Learning.

Usage:
    python -m src.models.cli train --dataset data/datasets/dev_1k
    python -m src.models.cli compare --dataset data/datasets/dev_1k
    python -m src.models.cli ablate --dataset data/datasets/dev_1k
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.models.config import ModelEvaluationConfig
from src.models.pipeline import TransactionModelingPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.models.cli",
        description="Transaction ML Training & Evaluation Engine (Phase 4)",
    )
    parser.add_argument(
        "command",
        choices=["train", "compare", "ablate", "audit", "all"],
        default="all",
        nargs="?",
        help="Action to execute (default: all)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/datasets/dev_1k",
        help="Path to the dataset directory containing features/ (default: data/datasets/dev_1k)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/phase4",
        help="Output directory for model artifacts and experiment results (default: models/phase4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Run without saving model artifacts to disk",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=" * 80)
    print("FRAUD DETECTION PLATFORM — TRANSACTION ML SUBSYSTEM (PHASE 4)")
    print("=" * 80)
    print(f"Command:        {args.command}")
    print(f"Dataset Path:   {args.dataset}")
    print(f"Artifacts Dir:  {args.output}")
    print(f"Random Seed:    {args.seed}")
    print("-" * 80)

    config = ModelEvaluationConfig(
        random_seed=args.seed,
        output_dir=args.output,
        dataset_path=args.dataset,
    )
    config.logistic.random_state = args.seed
    config.xgboost.random_state = args.seed
    config.lightgbm.random_state = args.seed
    config.isolation_forest.random_state = args.seed

    pipeline = TransactionModelingPipeline(config)
    results = pipeline.run(dataset_path=args.dataset, export=not args.no_export)

    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE COMPARISON (TEST SPLIT)")
    print("=" * 80)
    header = f"{'Model':<22} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Precision':<9} | {'Recall':<7} | {'F1':<6} | {'Thresh':<6} | {'Train(s)':<8} | {'Lat(ms)':<7}"
    print(header)
    print("-" * len(header))
    for row in results["comparison"]:
        print(
            f"{row['model']:<22} | {row['pr_auc']:<7.4f} | {row['roc_auc']:<7.4f} | {row['precision']:<9.4f} | "
            f"{row['recall']:<7.4f} | {row['f1']:<6.4f} | {row['threshold']:<6.4f} | {row['training_time_s']:<8.3f} | {row['inference_latency_ms']:<7.3f}"
        )

    print("\n" + "=" * 80)
    print("PROGRESSIVE FEATURE FAMILY ABLATION (PRIMARY MODEL: XGBOOST)")
    print("=" * 80)
    head_abl = f"{'Experiment':<24} | {'Features':<8} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Recall':<7} | {'Delta Baseline':<14} | {'Delta Full':<10}"
    print(head_abl)
    print("-" * len(head_abl))
    for res in results["progressive_ablation"]:
        print(
            f"{res.experiment_name:<24} | {res.feature_count:<8} | {res.pr_auc:<7.4f} | {res.roc_auc:<7.4f} | "
            f"{res.recall:<7.4f} | {res.pr_auc_delta_from_baseline:<+14.4f} | {res.pr_auc_delta_from_full:<+10.4f}"
        )

    print("\n" + "=" * 80)
    print("LEAVE-ONE-FAMILY-OUT ABLATION")
    print("=" * 80)
    for res in results["leave_one_out_ablation"]:
        print(
            f"{res.experiment_name:<26} | Features: {res.feature_count:<3} | PR-AUC: {res.pr_auc:.4f} | "
            f"PR-AUC Drop: {res.pr_auc_delta_from_full:<+.4f} | Recall: {res.recall:.4f}"
        )

    print("\n" + "=" * 80)
    print("FRAUD PATTERN DETECTION BREAKDOWN (PRIMARY MODEL: XGBOOST ON TEST)")
    print("=" * 80)
    xgb_summary = next((s for s in results["model_summaries"] if s.model_name == "xgboost"), None)
    if xgb_summary:
        print(f"{'Fraud Pattern':<22} | {'Count':<5} | {'TP':<4} | {'FN':<4} | {'Recall':<7} | {'Precision':<9} | {'Support Note'}")
        print("-" * 75)
        for p in xgb_summary.test_pattern_breakdown:
            note = "Low Support (n<5)" if p.is_low_support else "Adequate"
            print(f"{p.pattern_name:<22} | {p.sample_count:<5} | {p.true_positives:<4} | {p.false_negatives:<4} | {p.recall:<7.2%} | {p.precision:<9.2%} | {note}")

    print("\n" + "=" * 80)
    print("TEMPORAL / BEHAVIORAL DRIFT EVALUATION (TEST vs DRIFT_TEST)")
    print("=" * 80)
    if xgb_summary:
        drift = xgb_summary.drift_comparison
        print(f"PR-AUC Delta:   {drift.test_pr_auc:.4f} -> {drift.drift_pr_auc:.4f} ({drift.pr_auc_delta:+.4f})")
        print(f"Recall Delta:   {drift.test_recall:.4f} -> {drift.drift_recall:.4f} ({drift.recall_delta:+.4f})")
        print(f"F1 Delta:       {drift.test_f1:.4f} -> {drift.drift_f1:.4f} ({drift.f1_delta:+.4f})")
        print("\nPattern Recall Degradation:")
        for pat, delta in drift.pattern_drift_deltas.items():
            print(f"  - {pat:<22}: {delta:+.2%}")

    if not args.no_export:
        print("\n" + "=" * 80)
        print(f"Artifacts exported to: {args.output}")
        print(f"  |-- logistic_regression/ (model.pkl, metadata.json)")
        print(f"  |-- xgboost/             (model.json, metadata.json)")
        print(f"  |-- lightgbm/            (model.txt, metadata.json)")
        print(f"  |-- isolation_forest/    (model.pkl, metadata.json)")
        print(f"  `-- experiments/         (comparison.json, ablation.json, drift.json, *.json)")
        print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
