"""Graph anomaly detection and relational fraud scoring models."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.graph.config import GraphAnomalyConfig


class GraphAnomalyScorer:
    """Computes interpretable heuristic relational fraud scores and composite graph anomaly indices."""

    def __init__(self, config: GraphAnomalyConfig | None = None) -> None:
        self.config = config or GraphAnomalyConfig()

    def compute_relational_scores(
        self,
        df_features: pd.DataFrame,
    ) -> pd.DataFrame:
        """Calculate rule-based relational risk indices from extracted graph features."""
        df = df_features.copy()

        # 1. Fraud Ring Risk Index
        # High when multiple accounts share devices AND addresses, especially with emulators
        dev_sharing = df.get("graph_max_shared_device_accounts", 0).clip(upper=10) / 5.0
        addr_sharing = df.get("graph_max_shared_address_accounts", 0).clip(upper=10) / 5.0
        community_sz = df.get("community_size", 1).clip(upper=10) / 5.0
        emulator_presence = df.get("community_emulator_count", 0).clip(upper=3) / 3.0
        ff_presence = df.get("community_freight_forwarder_count", 0).clip(upper=3) / 3.0

        fraud_ring_raw = (
            0.30 * dev_sharing
            + 0.25 * addr_sharing
            + 0.20 * community_sz
            + 0.15 * emulator_presence
            + 0.10 * ff_presence
        )
        df["fraud_ring_risk_score"] = np.clip(fraud_ring_raw, 0.0, 1.0).round(4)

        # 2. Reseller / Mule Topology Risk Index
        # Multiple accounts sharing device and high peer Jaccard similarity
        peer_jaccard = df.get("graph_max_peer_jaccard", 0.0)
        peer_count = df.get("graph_total_shared_entity_peers", 0).clip(upper=10) / 5.0
        mule_raw = 0.50 * dev_sharing + 0.30 * peer_jaccard + 0.20 * peer_count
        df["reseller_mule_risk_score"] = np.clip(mule_raw, 0.0, 1.0).round(4)

        # 3. Promo Abuse Star Graph Risk Index
        # High when 1 device is used by many accounts with newly created account ratio
        new_acc_ratio = df.get("community_new_account_ratio", 0.0)
        star_dev = df.get("graph_device_account_degree", 0).clip(upper=10) / 5.0
        promo_raw = 0.60 * star_dev + 0.40 * new_acc_ratio
        df["promo_abuse_cluster_score"] = np.clip(promo_raw, 0.0, 1.0).round(4)

        # 4. Composite Graph Anomaly Score
        composite_raw = (
            self.config.fraud_ring_weight * df["fraud_ring_risk_score"]
            + self.config.mule_topology_weight * df["reseller_mule_risk_score"]
            + self.config.promo_abuse_weight * df["promo_abuse_cluster_score"]
        )
        df["composite_graph_anomaly_score"] = np.clip(composite_raw, 0.0, 1.0).round(4)

        return df


class GraphIsolationForestModel:
    """Unsupervised Isolation Forest detector fitted on topological graph features without labels."""

    def __init__(
        self,
        config: GraphAnomalyConfig | None = None,
        version: str = "1.0",
    ) -> None:
        self.name = "graph_isolation_forest"
        self.version = version
        self.config = config or GraphAnomalyConfig()
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.isolation_contamination,
            random_state=self.config.random_state,
        )
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,  # Strictly ignored
    ) -> GraphIsolationForestModel:
        """Fit preprocessing scalers and Isolation Forest on X_train graph features."""
        # Filter numeric features only
        numeric_cols = [
            c for c in X_train.columns
            if c.startswith("graph_") or c.startswith("community_") or c.endswith("_score")
        ]
        self.feature_names = numeric_cols
        X_num = X_train[numeric_cols]
        X_imp = self.imputer.fit_transform(X_num)
        X_scaled = self.scaler.fit_transform(X_imp)
        self.model.fit(X_scaled)
        self.is_fitted = True
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute normalized anomaly score in [0, 1]."""
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet!")

        X_num = X[self.feature_names]
        X_imp = self.imputer.transform(X_num)
        X_scaled = self.scaler.transform(X_imp)

        raw_scores = -self.model.score_samples(X_scaled)
        min_s = float(np.min(raw_scores))
        max_s = float(np.max(raw_scores))
        if max_s > min_s:
            norm_scores = (raw_scores - min_s) / (max_s - min_s)
        else:
            norm_scores = np.zeros_like(raw_scores)
        return norm_scores

    def save(self, output_dir: str | Path) -> Path:
        """Serialize model artifact and metadata to disk."""
        out_path = Path(output_dir) / self.name
        out_path.mkdir(parents=True, exist_ok=True)

        with open(out_path / "model.pkl", "wb") as f:
            pickle.dump({
                "imputer": self.imputer,
                "scaler": self.scaler,
                "model": self.model,
                "feature_names": self.feature_names,
                "config": self.config,
                "version": self.version,
            }, f)

        with open(out_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "model_name": self.name,
                "version": self.version,
                "feature_count": len(self.feature_names),
                "feature_names": self.feature_names,
                "config": {
                    "n_estimators": self.config.n_estimators,
                    "contamination": str(self.config.isolation_contamination),
                    "random_state": self.config.random_state,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> GraphIsolationForestModel:
        """Load serialized model artifact."""
        path = Path(model_dir)
        artifact_file = (
            path / "model.pkl"
            if (path / "model.pkl").exists()
            else path / "graph_isolation_forest" / "model.pkl"
        )

        with open(artifact_file, "rb") as f:
            data = pickle.load(f)

        instance = cls(config=data["config"], version=data["version"])
        instance.imputer = data["imputer"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        instance.feature_names = data["feature_names"]
        instance.is_fitted = True
        return instance
