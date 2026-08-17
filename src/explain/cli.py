"""Command-line interface for Phase 9 Explainability & Attribution Subsystem."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.explain.config import ExplanationConfig
from src.explain.pipeline import Phase9ExplainerPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.explain.cli",
        description="Phase 9 Explainability & SHAP Attribution Subsystem",
    )
    parser.add_argument(
        "command",
        choices=["explain", "batch", "all"],
        default="all",
        nargs="?",
        help="Action to execute (default: all)",
    )
    parser.add_argument(
        "--txn",
        type=str,
        default="TXN-003776",
        help="Transaction ID to explain (default: TXN-003776)",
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
        default="models/phase9",
        help="Output directory for explanation artifacts (default: models/phase9)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Number of batch samples to explain (default: 50)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("=" * 90)
    print("FRAUD DETECTION PLATFORM — EXPLAINABILITY & SHAP SUBSYSTEM (PHASE 9)")
    print("=" * 90)
    print(f"Command:        {args.command}")
    print(f"Dataset Path:   {args.dataset}")
    print(f"Output Dir:     {args.output}")
    print("-" * 90)

    config = ExplanationConfig(
        dataset_path=args.dataset,
        output_dir=args.output,
    )
    pipeline = Phase9ExplainerPipeline(config)

    if args.command in ("explain", "all"):
        print(f"\nGenerating Single-Transaction Dossier for {args.txn}...")
        dossier = pipeline.explain_transaction(args.txn, split_name="test")

        print("\n" + "=" * 90)
        print(f"TRANSACTION INVESTIGATION DOSSIER — {dossier.transaction_id}")
        print("=" * 90)
        print(f"Account ID:          {dossier.account_id}")
        print(f"Timestamp:           {dossier.timestamp}")
        print(f"Amount:              ${dossier.amount:.2f}")
        print(f"Unified Risk Score:  {dossier.unified_risk_score:.0f} / 1000")
        print(f"Policy Action:       {dossier.decision_action} (Hard Override: {dossier.is_hard_override})")
        print(f"\nAnalyst Narrative:\n> {dossier.analyst_narrative}")

        print("\nStandardized Reason Codes:")
        for rc in dossier.reason_codes:
            print(f"  • [{rc.code_id}] ({rc.category}): {rc.short_description} — Source: {rc.evidence_source}")

        print("\nMulti-Signal Modality Decomposition:")
        for inf in dossier.modality_attribution.modality_influences[:4]:
            print(f"  • {inf.modality_name:<34} | Calibrated P={inf.calibrated_probability:.4f} | SHAP={inf.meta_stacker_shap:+.4f} | Points={inf.risk_point_contribution:+.1f}")

        print("\nTop Contributing Transaction Features (TreeSHAP):")
        for f in dossier.transaction_attribution.top_positive_features[:5]:
            print(f"  • [INCREASES RISK] {f.feature_name:<30} = {f.feature_value:<8.2f} (SHAP: +{f.shap_value:.4f})")
        for f in dossier.transaction_attribution.top_negative_features[:3]:
            print(f"  • [REDUCES RISK]   {f.feature_name:<30} = {f.feature_value:<8.2f} (SHAP: {f.shap_value:.4f})")

        print("\nMathematical & Temporal Validation Audit:")
        print(f"  • TreeSHAP Residual:               {dossier.explanation_validation.tree_shap_residual:.6f} (Valid: {dossier.explanation_validation.is_shap_identity_valid})")
        print(f"  • Point-in-Time Temporal Guard:    {dossier.explanation_validation.is_point_in_time_valid}")
        print(f"  • Evidence Consistency Grounding:  {dossier.explanation_validation.is_evidence_consistent}")

    if args.command in ("batch", "all"):
        print(f"\nRunning Batch Explanation Pipeline ({args.samples} samples)...")
        batch_res = pipeline.run_batch_explanations(split_name="test", max_samples=args.samples, export=True)
        print(f"Successfully processed {batch_res['total_explained']} transactions.")
        print(f"Top Global Feature Drivers: {[f['feature'] for f in batch_res['top_global_features'][:5]]}")
        print(f"\nInvestigation dossiers exported to: {args.output}/dossiers/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
