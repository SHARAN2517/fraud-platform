"""Command-line interface for Point-in-Time Heterogeneous GNN Subsystem."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.models.gnn.config import Phase7Config
from src.models.gnn.pipeline import Phase7GNNPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.models.gnn.cli",
        description="Phase 7 Point-in-Time Heterogeneous GNN & Representation Learning",
    )
    parser.add_argument(
        "command",
        choices=["train", "evaluate", "embeddings", "all"],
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
        default="models/phase7",
        help="Output directory for model artifacts (default: models/phase7)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Training epochs (default: 40)",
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

    print("=" * 85)
    print("FRAUD DETECTION PLATFORM — POINT-IN-TIME HETEROGENEOUS GNN (PHASE 7)")
    print("=" * 85)
    print(f"Command:        {args.command}")
    print(f"Dataset Path:   {args.dataset}")
    print(f"Output Dir:     {args.output}")
    print(f"Epochs:         {args.epochs}")
    print(f"Random Seed:    {args.seed}")
    print("-" * 85)

    config = Phase7Config(
        random_seed=args.seed,
        dataset_path=args.dataset,
        output_dir=args.output,
    )
    config.training.epochs = args.epochs
    config.training.random_seed = args.seed

    pipeline = Phase7GNNPipeline(config)
    results = pipeline.run(dataset_path=args.dataset, export=not args.no_export)

    print("\n" + "=" * 85)
    print("PHASE 7 SIX-MODEL EXPERIMENTAL LADDER (TEST SPLIT)")
    print("=" * 85)
    header = f"{'Model':<48} | {'PR-AUC':<7} | {'ROC-AUC':<7} | {'Precision':<9} | {'Recall':<7} | {'F1':<6}"
    print(header)
    print("-" * len(header))
    for row in results["comparison"]:
        print(
            f"{row['model']:<48} | {row['pr_auc']:<7.4f} | {row['roc_auc']:<7.4f} | {row['precision']:<9.4f} | "
            f"{row['recall']:<7.4f} | {row['f1']:<6.4f}"
        )

    print("\n" + "=" * 85)
    print("PATTERN-LEVEL DETECTION RECALL ACROSS MODALITIES")
    print("=" * 85)
    p_header = f"{'Pattern':<20} | {'Count':<5} | {'P4 XGB':<8} | {'P6 Graph':<8} | {'Multi XGB':<9} | {'GraphSAGE':<9} | {'GAT':<6} | {'GNN+Txn'}"
    print(p_header)
    print("-" * len(p_header))
    for r in results["pattern_recalls"]:
        print(
            f"{r.pattern_name:<20} | {r.sample_count:<5} | {r.phase4_xgb_recall:<8.1%} | {r.phase6_graph_if_recall:<8.1%} | "
            f"{r.classical_multimodal_recall:<9.1%} | {r.graphsage_recall:<9.1%} | {r.gat_recall:<6.1%} | {r.gnn_multimodal_recall:.1%}"
        )

    print("\n" + "=" * 85)
    print("LEGITIMATE ENTITY-SHARING SAFETY EVALUATION (91 Accounts)")
    print("=" * 85)
    lf = results["legitimate_sharing_fpr"]
    print(f"Total Shared Legitimate Accounts: {lf.total_shared_legitimate}")
    print(f"  - Phase 4 XGBoost FPR:          {lf.phase4_xgb_fpr:.2%}")
    print(f"  - Phase 6 Graph IF FPR:         {lf.phase6_graph_if_fpr:.2%}")
    print(f"  - Classical Multimodal FPR:     {lf.classical_multimodal_fpr:.2%}")
    print(f"  - Heterogeneous GraphSAGE FPR:  {lf.graphsage_fpr:.2%}")
    print(f"  - Heterogeneous GAT FPR:        {lf.gat_fpr:.2%}")
    print(f"  - GNN + Transaction Multi FPR:  {lf.gnn_multimodal_fpr:.2%}")

    print("\n" + "=" * 85)
    print("QUANTITATIVE LATENT SPACE TOPOLOGY ANALYSIS")
    print("=" * 85)
    top = results["latent_space_topology"]
    print(f"Overall Binary Silhouette Score (Cosine): {top.overall_silhouette_score:.4f}")
    print(f"Household Sharing vs Fraud Ring Distance: {top.household_sharing_vs_fraud_ring_distance:.4f}")
    print("-" * 85)
    print(f"{'Cluster':<22} | {'Count':<5} | {'Intra-Cluster Dist':<18} | {'Dist to Legit Center':<20} | {'NN Purity'}")
    print("-" * 85)
    for c in top.cluster_metrics:
        print(f"{c.pattern_name:<22} | {c.sample_count:<5} | {c.intra_cluster_mean_distance:<18.4f} | {c.distance_to_legitimate_center:<20.4f} | {c.nearest_neighbor_purity:.2%}")

    if not args.no_export:
        print("\n" + "=" * 85)
        print(f"Artifacts exported to: {args.output}")
        print(f"  |-- hetero_graphsage.pt / hetero_gat.pt / gnn_multimodal.pt")
        print(f"  `-- experiments/gnn_model_comparison.json")
        print(f"Dataset GNN matrices exported to: {args.dataset}/gnn/")
        print(f"  |-- gnn_scores_test.csv")
        print(f"  `-- gnn_embeddings_test.csv")
        print("=" * 85)

    return 0


if __name__ == "__main__":
    sys.exit(main())
