"""Command-line interface for Phase 6 Graph Intelligence Subsystem."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.graph.config import Phase6Config
from src.graph.pipeline import Phase6GraphPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.graph.cli",
        description="Phase 6 Temporal Graph Intelligence & Relational Anomaly Subsystem",
    )
    parser.add_argument(
        "command",
        choices=["build", "features", "anomaly", "all"],
        default="all",
        nargs="?",
        help="Action to execute (default: all)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/datasets/dev_1k",
        help="Path to dataset directory (default: data/datasets/dev_1k)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/phase6",
        help="Output directory for model artifacts (default: models/phase6)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Run without writing artifacts to disk",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=" * 80)
    print("FRAUD DETECTION PLATFORM — GRAPH INTELLIGENCE SUBSYSTEM (PHASE 6)")
    print("=" * 80)
    print(f"Command:        {args.command}")
    print(f"Dataset Path:   {args.dataset}")
    print(f"Output Dir:     {args.output}")
    print(f"Random Seed:    {args.seed}")
    print("-" * 80)

    config = Phase6Config(
        random_seed=args.seed,
        dataset_path=args.dataset,
        output_dir=args.output,
    )
    config.anomaly.random_state = args.seed

    pipeline = Phase6GraphPipeline(config)
    results = pipeline.run(dataset_path=args.dataset, export=not args.no_export)

    print("\n" + "=" * 80)
    print("PHASE 6 GRAPH MODEL COMPARISON (TEST SPLIT)")
    print("=" * 80)
    header = f"{'Model':<35} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Precision':<9} | {'Recall':<7} | {'F1':<6} | {'Thresh':<6}"
    print(header)
    print("-" * len(header))
    for row in results["comparison"]:
        print(
            f"{row['model']:<35} | {row['pr_auc']:<7.4f} | {row['roc_auc']:<7.4f} | {row['precision']:<9.4f} | "
            f"{row['recall']:<7.4f} | {row['f1']:<6.4f} | {row['threshold']:<6.4f}"
        )

    print("\n" + "=" * 80)
    print("RELATIONAL FRAUD PATTERN DETECTION (RECALL ACROSS MODELS)")
    print("=" * 80)
    print(f"{'Fraud Pattern':<22} | {'Count':<5} | {'Phase 4 XGB':<11} | {'Phase 5 Beh':<11} | {'Phase 6 Graph IF':<16} | {'Phase 6 Comp'}")
    print("-" * 85)
    for r in results["relational_fraud_patterns"]:
        print(
            f"{r.pattern_name:<22} | {r.sample_count:<5} | {r.phase4_xgb_recall:<11.2%} | "
            f"{r.phase5_behavioral_recall:<11.2%} | {r.phase6_graph_if_recall:<16.2%} | {r.phase6_composite_graph_recall:.2%}"
        )

    print("\n" + "=" * 80)
    print("LEGITIMATE ENTITY-SHARING FALSE POSITIVE ANALYSIS")
    print("=" * 80)
    lf = results["legitimate_sharing_fpr"]
    print(f"Total Shared Legitimate Accounts: {lf.total_shared_legitimate}")
    print(f"  - Phase 4 XGBoost False Positives:  {lf.flagged_by_phase4_xgb:<3} (FPR = {lf.fpr_phase4_xgb:.2%})")
    print(f"  - Phase 5 Behavioral Model:         {lf.flagged_by_phase5_behavioral:<3} (FPR = {lf.fpr_phase5_behavioral:.2%})")
    print(f"  - Phase 6 Graph Isolation Forest:   {lf.flagged_by_phase6_graph:<3} (FPR = {lf.fpr_phase6_graph:.2%})")

    print("\n" + "=" * 80)
    print("TEMPORAL DRIFT EVALUATION (TEST vs DRIFT_TEST)")
    print("=" * 80)
    for m_name, d_data in results["drift_comparison"].items():
        print(f"{m_name:<28}: Test PR-AUC {d_data['test_pr_auc']:.4f} -> Drift PR-AUC {d_data['drift_pr_auc']:.4f} (Delta = {d_data['delta_pr_auc']:+.4f})")

    if not args.no_export:
        print("\n" + "=" * 80)
        print(f"Artifacts exported to: {args.output}")
        print(f"  |-- graph_isolation_forest/ (model.pkl, metadata.json)")
        print(f"  `-- experiments/            (graph_model_comparison.json)")
        print(f"Dataset graph matrices exported to: {args.dataset}/graph/")
        print(f"  |-- graph_features_train.csv")
        print(f"  |-- graph_features_validation.csv")
        print(f"  |-- graph_features_test.csv")
        print(f"  |-- graph_features_drift_test.csv")
        print(f"  `-- graph_scores_test.csv")
        print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
