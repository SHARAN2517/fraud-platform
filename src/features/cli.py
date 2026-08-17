"""Command-line interface for the feature engineering pipeline.

Usage:
    python -m src.features.cli --dataset data/datasets/dev_1k
    python -m src.features.cli --name dev_1k
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.features.config import FeatureConfig
from src.features.pipeline import FeaturePipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.features.cli",
        description="Feature Engineering & Feature Store Pipeline (Phase 3)",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Path to the Phase 2 dataset directory (e.g., data/datasets/dev_1k)",
    )
    parser.add_argument(
        "--name", type=str, default="dev_1k",
        help="Dataset name subdirectory in data/datasets (default: dev_1k)",
    )
    parser.add_argument(
        "--output", type=str, default="data/datasets",
        help="Base datasets directory (default: data/datasets)",
    )
    parser.add_argument(
        "--no-export", action="store_true",
        help="Run feature extraction and validation without writing CSV files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ds_path = Path(args.dataset) if args.dataset else Path(args.output) / args.name

    print("=" * 75)
    print("FRAUD DETECTION PLATFORM - FEATURE ENGINEERING PIPELINE (PHASE 3)")
    print("=" * 75)
    print(f"Dataset Path:    {ds_path}")
    print(f"Export Enabled:  {not args.no_export}")
    print("-" * 75)

    config = FeatureConfig(
        output_dir=args.output,
        dataset_name=args.name,
    )

    t0 = time.time()
    pipeline = FeaturePipeline(config)
    features_df, report, summary = pipeline.run(dataset_path=ds_path, export=not args.no_export)
    elapsed = time.time() - t0

    print("\n[OK] FEATURE EXTRACTION COMPLETE")
    print(f"Elapsed Time:       {elapsed:.2f}s")
    print(f"Total Transactions: {len(features_df):,}")
    print(f"Total Features:     {summary['total_features']}")
    print(f"Load Time:          {summary['load_time_seconds']:.2f}s")
    print(f"Extract Time:       {summary['extract_time_seconds']:.2f}s")

    print("\nCHRONOLOGICAL SPLITS:")
    for s_name, count in summary["split_counts"].items():
        pct = (count / len(features_df)) * 100.0 if len(features_df) > 0 else 0
        print(f"  - {s_name:<12}: {count:,} ({pct:.1f}%)")

    print("\nFEATURE QUALITY & VALIDATION REPORT:")
    print(f"Validation Status:  {'PASS' if report.is_valid else 'FAIL'}")
    print(f"Schema Errors:      {len(report.schema_errors)}")
    print(f"Missingness Errors: {len(report.missingness_violations)}")
    print(f"Constant Features:  {len(report.constant_features)}")
    print(f"High Corr Pairs:    {len(report.highly_correlated_pairs)}")

    if report.schema_errors:
        print("\nSCHEMA ERRORS:")
        for err in report.schema_errors[:5]:
            print(f"  - {err}")

    if report.missingness_violations:
        print("\nMISSINGNESS VIOLATIONS:")
        for err in report.missingness_violations[:5]:
            print(f"  - {err}")

    if not args.no_export:
        out_dir = ds_path / "features"
        print(f"\nEngineered feature sets saved to: {out_dir}")
        print("  |-- full_feature_matrix.csv")
        print("  |-- training_features.csv    (Train split)")
        print("  |-- validation_features.csv  (Validation split)")
        print("  |-- test_features.csv        (Test split)")
        print("  |-- drift_test_features.csv  (Drift test split)")
        print("  |-- transaction_features.csv (Context + Account + Velocity)")
        print("  |-- behavioral_features.csv  (Sessions + Deviation + Device/Net)")
        print("  |-- graph_features.csv       (Graph tabular + Merchant/Address)")
        print("  |-- feature_registry.json    (Complete metadata & lineage catalog)")
        print("  `-- feature_quality_report.json")

    print("=" * 75)
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
