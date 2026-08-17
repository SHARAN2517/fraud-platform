"""End-to-end feature engineering pipeline.

Orchestrates:
1. Loading raw Phase 2 relational, graph, and timeline data.
2. Point-in-time feature extraction across all 12 feature families.
3. Feature quality, schema, and missingness validation.
4. Preserving Phase 2 chronological split boundaries (train, validation, test, drift_test).
5. Exporting partitioned feature datasets, registry documentation, and quality reports.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from src.features.config import FeatureConfig
from src.features.extractor import FeatureExtractor
from src.features.loader import Phase2DataLoader, Phase2DataContainer
from src.features.registry import FeatureRegistry
from src.features.validation import FeatureValidator, FeatureValidationReport


class FeaturePipeline:
    """Orchestrator for feature extraction, validation, and dataset generation."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self.registry = FeatureRegistry()

    def run(
        self,
        dataset_path: str | Path | None = None,
        export: bool = True,
    ) -> tuple[pd.DataFrame, FeatureValidationReport, dict[str, Any]]:
        """Run the end-to-end feature pipeline."""
        ds_path = Path(dataset_path or (Path(self.config.output_dir) / self.config.dataset_name))

        # 1. Load Data
        t0 = time.time()
        loader = Phase2DataLoader(ds_path)
        container = loader.load()
        load_time = time.time() - t0

        # 2. Extract Features
        t0 = time.time()
        extractor = FeatureExtractor(container, config=self.config, registry=self.registry)
        features_df = extractor.extract_features()
        extract_time = time.time() - t0

        # 3. Validate Features
        validator = FeatureValidator(self.registry)
        val_report = validator.validate(features_df)

        # 4. Attach Phase 2 Temporal Splits
        if container.splits is not None and not container.splits.empty:
            split_map = container.splits.set_index("transaction_id")["split_name"].to_dict()
            features_df["split_name"] = features_df["transaction_id"].map(split_map).fillna("train")
        else:
            # Fallback to chronological ratio cutoffs if splits.csv is missing
            total_n = len(features_df)
            train_end = int(total_n * 0.60)
            val_end = train_end + int(total_n * 0.15)
            test_end = val_end + int(total_n * 0.15)
            
            splits_list = []
            for i in range(total_n):
                if i < train_end:
                    splits_list.append("train")
                elif i < val_end:
                    splits_list.append("validation")
                elif i < test_end:
                    splits_list.append("test")
                else:
                    splits_list.append("drift_test")
            features_df["split_name"] = splits_list

        # 5. Export Datasets
        summary: dict[str, Any] = {}
        if export:
            out_dir = ds_path / "features"
            out_dir.mkdir(parents=True, exist_ok=True)

            # Export Full Matrix
            features_df.to_csv(out_dir / "full_feature_matrix.csv", index=False)

            # Export Chronological Splits
            for split_name in ["train", "validation", "test", "drift_test"]:
                split_df = features_df[features_df["split_name"] == split_name].drop(columns=["split_name"])
                fname = f"training_features.csv" if split_name == "train" else f"{split_name}_features.csv"
                split_df.to_csv(out_dir / fname, index=False)

            # Export Specialized Feature Sets
            tx_cols = [f.name for f in self.registry.list_features() if f.family in ("transaction_context", "account_history", "velocity", "temporal_cyclical")]
            tx_df = features_df[["transaction_id", "account_id", "timestamp"] + [c for c in tx_cols if c in features_df.columns]]
            tx_df.to_csv(out_dir / "transaction_features.csv", index=False)

            beh_cols = [f.name for f in self.registry.list_features() if f.family in ("session_dynamics", "behavioral_deviation", "device_intelligence", "network_ip")]
            beh_df = features_df[["transaction_id", "account_id", "timestamp"] + [c for c in beh_cols if c in features_df.columns]]
            beh_df.to_csv(out_dir / "behavioral_features.csv", index=False)

            graph_cols = [f.name for f in self.registry.list_features() if f.family in ("graph_tabular", "merchant_seller", "address_geography")]
            graph_df = features_df[["transaction_id", "account_id", "timestamp"] + [c for c in graph_cols if c in features_df.columns]]
            graph_df.to_csv(out_dir / "graph_features.csv", index=False)

            # Export Registry JSON
            self.registry.save_json(out_dir / "feature_registry.json")

            # Export Quality Report
            with open(out_dir / "feature_quality_report.json", "w", encoding="utf-8") as f:
                json.dump(val_report.to_dict(), f, indent=2)

        summary = {
            "dataset_name": container.dataset_name,
            "total_transactions": len(features_df),
            "total_features": len(self.registry.list_features()),
            "load_time_seconds": round(load_time, 3),
            "extract_time_seconds": round(extract_time, 3),
            "validation": {
                "is_valid": val_report.is_valid,
                "schema_errors": len(val_report.schema_errors),
                "missingness_violations": len(val_report.missingness_violations),
                "constant_features": len(val_report.constant_features),
            },
            "split_counts": features_df["split_name"].value_counts().to_dict(),
        }

        return features_df, val_report, summary
