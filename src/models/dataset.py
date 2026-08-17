"""Dataset loader, preprocessor, and schema compatibility enforcement for ML models.

Enforces:
1. Strict model/data contract against feature_registry.json.
2. Complete target isolation: labels never enter feature matrix X.
3. Chronological split preservation (TRAIN, VALIDATION, TEST, DRIFT_TEST).
4. Preprocessing fitted strictly on TRAIN to avoid leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


@dataclass
class SplitData:
    """Container for a single chronological dataset split."""
    name: str
    X: pd.DataFrame
    y: np.ndarray
    transaction_ids: np.ndarray
    metadata: pd.DataFrame  # Contains ground truth pattern, severity, timestamp for analysis


@dataclass
class PreparedDataset:
    """Preprocessed and validated feature partitions ready for model training."""
    train: SplitData
    val: SplitData
    test: SplitData
    drift_test: SplitData
    feature_names: list[str]
    raw_feature_names: list[str]
    registry_version: str


class DatasetLoader:
    """Loads Phase 3 feature matrices, validates against registry, and encodes features."""

    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path)
        self.feat_dir = self.dataset_path / "features"
        self.sql_dir = self.dataset_path / "sql"
        self.aux_dir = self.dataset_path / "auxiliary"

    def load_and_preprocess(self) -> PreparedDataset:
        """Load datasets, enforce registry contract, isolate target, and encode categorical columns."""
        # 1. Load Registry & Quality Report
        reg_path = self.feat_dir / "feature_registry.json"
        if not reg_path.exists():
            raise FileNotFoundError(f"Missing feature registry: {reg_path}")

        with open(reg_path, "r", encoding="utf-8") as f:
            reg_dict = json.load(f)

        registered_features = list(reg_dict["features"].keys())
        registry_version = "1.0"

        # 2. Load Raw Splits
        train_df = pd.read_csv(self.feat_dir / "training_features.csv")
        val_df = pd.read_csv(self.feat_dir / "validation_features.csv")
        test_df = pd.read_csv(self.feat_dir / "test_features.csv")
        drift_df = pd.read_csv(self.feat_dir / "drift_test_features.csv")

        # 3. Load Targets and Ground Truth
        labels_df = pd.read_csv(self.sql_dir / "labels.csv").set_index("transaction_id")
        gt_df = pd.read_csv(self.aux_dir / "ground_truth.csv").set_index("transaction_id") if (self.aux_dir / "ground_truth.csv").exists() else None

        # 4. Strict Contract Check: ensure all registered features exist in training dataset
        dataset_feature_cols = [c for c in train_df.columns if c not in ("transaction_id", "account_id", "timestamp", "split_name")]
        missing_feats = set(registered_features) - set(dataset_feature_cols)
        if missing_feats:
            raise ValueError(f"Feature registry contract violated! Missing {len(missing_feats)} features in dataset: {missing_feats}")

        # Ensure identical column ordering across all splits
        feature_cols = [f for f in registered_features if f in train_df.columns]

        # 5. Build Preprocessing Pipeline on TRAIN only
        X_train_raw = train_df[feature_cols].copy()
        
        # Categorical columns to encode
        cat_cols = [c for c in feature_cols if X_train_raw[c].dtype == "object" or reg_dict["features"][c]["dtype"] == "str"]
        num_cols = [c for c in feature_cols if c not in cat_cols]

        # Fit OneHotEncoder on train
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if cat_cols:
            encoder.fit(X_train_raw[cat_cols].fillna("unknown"))
            encoded_cat_names = list(encoder.get_feature_names_out(cat_cols))
        else:
            encoded_cat_names = []

        all_encoded_feature_names = num_cols + encoded_cat_names

        # Helper to transform split DataFrame
        def transform_split(df: pd.DataFrame, split_name: str) -> SplitData:
            t_ids = df["transaction_id"].to_numpy()
            y = np.array([labels_df.loc[tid, "fraud_label"] if tid in labels_df.index else 0 for tid in t_ids], dtype=int)

            # Metadata for pattern breakdown
            meta_rows = []
            for tid in t_ids:
                row_meta = {"transaction_id": tid}
                if gt_df is not None and tid in gt_df.index:
                    row_meta["fraud_pattern"] = gt_df.loc[tid, "fraud_pattern"]
                    row_meta["fraud_severity"] = gt_df.loc[tid, "fraud_severity"]
                else:
                    row_meta["fraud_pattern"] = "legitimate"
                    row_meta["fraud_severity"] = "none"
                meta_rows.append(row_meta)
            meta_df = pd.DataFrame(meta_rows)

            # Numeric features (preserve nulls for tree models or fill median for linear)
            X_num = df[num_cols].copy()
            # Ensure bools are converted to float
            for col in num_cols:
                if X_num[col].dtype == "bool":
                    X_num[col] = X_num[col].astype(float)

            # Categorical one-hot features
            if cat_cols:
                X_cat = pd.DataFrame(
                    encoder.transform(df[cat_cols].fillna("unknown")),
                    columns=encoded_cat_names,
                    index=df.index,
                )
                X_proc = pd.concat([X_num, X_cat], axis=1)
            else:
                X_proc = X_num

            # Ensure column order matches all_encoded_feature_names
            X_proc = X_proc[all_encoded_feature_names]

            return SplitData(
                name=split_name,
                X=X_proc,
                y=y,
                transaction_ids=t_ids,
                metadata=meta_df,
            )

        train_data = transform_split(train_df, "train")
        val_data = transform_split(val_df, "validation")
        test_data = transform_split(test_df, "test")
        drift_data = transform_split(drift_df, "drift_test")

        return PreparedDataset(
            train=train_data,
            val=val_data,
            test=test_data,
            drift_test=drift_data,
            feature_names=all_encoded_feature_names,
            raw_feature_names=feature_cols,
            registry_version=registry_version,
        )
