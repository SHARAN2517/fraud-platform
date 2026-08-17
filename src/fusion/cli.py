"""Command-line interface for Phase 8 Multi-Signal Risk Fusion Engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.fusion.config import Phase8Config
from src.fusion.pipeline import Phase8FusionPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.fusion.cli",
        description="Phase 8 Multi-Signal Risk Fusion Engine & Decision Routing",
    )
    parser.add_argument(
        "command",
        choices=["train", "evaluate", "ablation", "all"],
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
        default="models/phase8",
        help="Output directory for model artifacts (default: models/phase8)",
    )
    parser.add_argument(
        "--calibrator",
        choices=["isotonic", "sigmoid"],
        default="isotonic",
        help="Probability calibration method (default: isotonic)",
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

    print("=" * 90)
    print("FRAUD DETECTION PLATFORM — MULTI-SIGNAL RISK FUSION ENGINE (PHASE 8)")
    print("=" * 90)
    print(f"Command:             {args.command}")
    print(f"Dataset Path:        {args.dataset}")
    print(f"Output Dir:          {args.output}")
    print(f"Calibrator:          {args.calibrator}")
    print(f"Random Seed:         {args.seed}")
    print("-" * 90)

    config = Phase8Config(
        random_seed=args.seed,
        dataset_path=args.dataset,
        output_dir=args.output,
        calibration_method=args.calibrator,
    )

    pipeline = Phase8FusionPipeline(config)
    results = pipeline.run(dataset_path=args.dataset, export=not args.no_export)

    print("\n" + "=" * 90)
    print("PHASE 8 COMPARATIVE ABLATION LADDER (TEST SPLIT)")
    print("=" * 90)
    header = f"{'Model / Modality Architecture':<48} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Precision':<9} | {'Recall':<7} | {'F1':<6}"
    print(header)
    print("-" * len(header))
    for row in results["ablation_ladder"]:
        print(
            f"{row['model']:<48} | {row['pr_auc']:<7.4f} | {row['roc_auc']:<7.4f} | {row['precision']:<9.4f} | "
            f"{row['recall']:<7.4f} | {row['f1']:<6.4f}"
        )

    print("\n" + "=" * 90)
    print("PATTERN-LEVEL FRAUD RECALL ACROSS MODALITIES & FUSION")
    print("=" * 90)
    p_header = f"{'Pattern':<20} | {'Count':<5} | {'P4 XGB':<8} | {'P5 Behav':<8} | {'P6 Graph':<8} | {'P7 GNN':<7} | {'Equal Avg':<9} | {'Hierarchical'}"
    print(p_header)
    print("-" * len(p_header))
    for r in results["pattern_recalls"]:
        print(
            f"{r.pattern_name:<20} | {r.sample_count:<5} | {r.p4_xgb_recall:<8.1%} | {r.p5_behav_recall:<8.1%} | "
            f"{r.p6_graph_recall:<8.1%} | {r.p7_gnn_recall:<7.1%} | {r.equal_weights_recall:<9.1%} | {r.hierarchical_fusion_recall:.1%}"
        )

    print("\n" + "=" * 90)
    print("LEGITIMATE ENTITY-SHARING SAFETY EVALUATION (91 Accounts)")
    print("=" * 90)
    lf = results["legitimate_sharing_fpr"]
    print(f"Total Shared Legitimate Accounts: {lf.total_shared_legitimate}")
    print(f"  - Phase 4 XGBoost FPR:          {lf.p4_xgb_fpr:.2%}")
    print(f"  - Phase 5 Behavioral IF FPR:    {lf.p5_behav_fpr:.2%}")
    print(f"  - Phase 6 Graph IF FPR:         {lf.p6_graph_fpr:.2%}")
    print(f"  - Phase 7 Hetero GraphSAGE FPR: {lf.p7_gnn_fpr:.2%}")
    print(f"  - Equal-Weights Simple Avg FPR: {lf.equal_weights_fpr:.2%}")
    print(f"  - Hierarchical Risk Fusion FPR: {lf.hierarchical_fusion_fpr:.2%}")

    print("\n" + "=" * 90)
    print("DYNAMIC FRICTION & DECISION POLICY ROUTING")
    print("=" * 90)
    db = results["decision_breakdown"]
    print(f"Total Evaluated Transactions:    {db.total_transactions}")
    print(f"  - ALLOW (R < 300):             {db.allow_count} ({db.allow_pct:.1%})")
    print(f"  - STEP_UP_2FA (300 <= R < 600): {db.step_up_count} ({db.step_up_pct:.1%})")
    print(f"  - MANUAL_REVIEW (600 <= R < 800): {db.review_count} ({db.review_pct:.1%})")
    print(f"  - DECLINE (R >= 800):          {db.decline_count} ({db.decline_pct:.1%})")
    print(f"Overall Policy Friction Rate:    {db.overall_friction_pct:.1%}")
    print(f"Legitimate User Friction Rate:   {db.legitimate_user_friction_pct:.1%}")
    print(f"Fraud Block + Challenge Rate:    {db.fraud_block_plus_challenge_rate:.1%}")

    if not args.no_export:
        print("\n" + "=" * 90)
        print(f"Artifacts exported to: {args.output}")
        print(f"  |-- calibrators/ (calibrators.pkl, calibration_metrics.json)")
        print(f"  |-- meta_stacker.pkl / fusion_config.json")
        print(f"  `-- experiments/fusion_model_comparison.json")
        print(f"Dataset fusion scores exported to: {args.dataset}/fusion/")
        print(f"  `-- fused_scores_test.csv")
        print("=" * 90)

    return 0


if __name__ == "__main__":
    sys.exit(main())
