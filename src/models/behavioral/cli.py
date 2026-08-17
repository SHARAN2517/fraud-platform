"""Command-line interface for Phase 5 Behavioral ML & Sequence Intelligence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.models.behavioral.config import Phase5Config
from src.models.behavioral.pipeline import Phase5BehavioralPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.models.behavioral.cli",
        description="Phase 5 Behavioral ML & Sequence Intelligence Engine",
    )
    parser.add_argument(
        "command",
        choices=["train", "compare", "lead-time", "ablate", "all"],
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
        default="models/phase5",
        help="Output directory for model artifacts (default: models/phase5)",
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
    print("FRAUD DETECTION PLATFORM — BEHAVIORAL ML SUBSYSTEM (PHASE 5)")
    print("=" * 80)
    print(f"Command:        {args.command}")
    print(f"Dataset Path:   {args.dataset}")
    print(f"Output Dir:     {args.output}")
    print(f"Random Seed:    {args.seed}")
    print("-" * 80)

    config = Phase5Config(
        random_seed=args.seed,
        dataset_path=args.dataset,
        output_dir=args.output,
    )
    config.lstm_autoencoder.random_seed = args.seed
    config.anomaly.random_state = args.seed

    pipeline = Phase5BehavioralPipeline(config)
    results = pipeline.run(dataset_path=args.dataset, export=not args.no_export)

    print("\n" + "=" * 80)
    print("PHASE 5 MODEL PERFORMANCE COMPARISON (TEST SPLIT)")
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
    print("LEGITIMATE HARD-NEGATIVE FALSE POSITIVE ANALYSIS")
    print("=" * 80)
    hn = results["hard_negative_analysis"]
    print(f"Total High-Amount / Benign Anomalies: {hn.total_hard_negatives}")
    print(f"  - Phase 4 XGBoost False Positives:  {hn.flagged_by_phase4_xgb:<3} (FPR = {hn.fpr_phase4_xgb:.2%})")
    print(f"  - Phase 5 Behavioral Autoencoder:   {hn.flagged_by_phase5_behavioral:<3} (FPR = {hn.fpr_phase5_behavioral:.2%})")
    print(f"  - Combined Model False Positives:   {hn.flagged_by_combined:<3} (FPR = {hn.fpr_combined:.2%})")

    print("\n" + "=" * 80)
    print("CAMOUFLAGED & ORGANIC FRAUD RECALL COMPARISON")
    print("=" * 80)
    print(f"{'Fraud Pattern':<22} | {'Count':<5} | {'Phase 4 XGB':<11} | {'Phase 5 LSTM-AE':<15} | {'Combined'}")
    print("-" * 75)
    for c in results["camouflaged_fraud_analysis"]:
        print(f"{c.pattern_name:<22} | {c.total_samples:<5} | {c.recall_phase4_xgb:<11.2%} | {c.recall_phase5_behavioral:<15.2%} | {c.recall_combined:.2%}")

    print("\n" + "=" * 80)
    print("TEMPORAL LEAD-TIME ANALYSIS (SYNTHETIC LEAD TIME BEFORE TXN T)")
    print("=" * 80)
    lt = results["lead_time_report"]
    print(f"Operating Threshold: {lt.operating_threshold:.4f}")
    print(f"{'Offset':<15} | {'Total Fraud':<11} | {'Detected':<8} | {'Detection Rate':<14} | {'Mean Score'}")
    print("-" * 65)
    for iv in lt.intervals:
        print(f"T - {iv.offset_minutes:<2} mins   | {iv.total_fraud_events:<11} | {iv.detected_fraud_events:<8} | {iv.detection_rate:<14.2%} | {iv.mean_anomaly_score:.4f}")

    print("\n" + "=" * 80)
    print("SEQUENCE LENGTH ABLATION (N in [5, 10, 25, 50])")
    print("=" * 80)
    print(f"{'Sequence Length':<16} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Precision':<9} | {'Recall':<7} | {'F1':<6}")
    print("-" * 65)
    for ab in results["sequence_length_ablation"]:
        print(f"N = {ab.sequence_length:<12} | {ab.pr_auc:<7.4f} | {ab.roc_auc:<7.4f} | {ab.precision:<9.4f} | {ab.recall:<7.4f} | {ab.f1:<6.4f}")

    print("\n" + "=" * 80)
    print("TEMPORAL DRIFT EVALUATION (TEST vs DRIFT_TEST)")
    print("=" * 80)
    for m_name, d_data in results["drift_comparison"].items():
        print(f"{m_name:<25}: Test PR-AUC {d_data['test_pr_auc']:.4f} -> Drift PR-AUC {d_data['drift_pr_auc']:.4f} (Delta = {d_data['delta_pr_auc']:+.4f})")

    if not args.no_export:
        print("\n" + "=" * 80)
        print(f"Artifacts exported to: {args.output}")
        print(f"  |-- behavioral_isolation_forest/ (model.pkl, metadata.json)")
        print(f"  |-- lstm_sequence_autoencoder/   (model.pt, metadata.json)")
        print(f"  `-- experiments/                 (behavioral_model_comparison.json, lead_time_analysis.json, sequence_ablation.json)")
        print(f"Dataset scores exported to: {args.dataset}/behavioral/")
        print(f"  |-- behavioral_scores_test.csv")
        print(f"  `-- behavioral_scores_drift.csv")
        print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
