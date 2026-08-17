"""Unsupervised behavioral anomaly detector operating on historical deviation feature matrices."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.models.behavioral.config import BehavioralAnomalyConfig


class BehavioralIsolationForestModel:
    """Unsupervised Isolation Forest detector fitted on behavioral deviation matrices without labels."""

    def __init__(
        self,
        config: BehavioralAnomalyConfig | None = None,
        version: str = "1.0",
    ) -> None:
        self.name = "behavioral_isolation_forest"
        self.version = version
        self.config = config or BehavioralAnomalyConfig()
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            random_state=self.config.random_state,
        )
        self.feature_names: list[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,  # Strictly ignored
    ) -> BehavioralIsolationForestModel:
        """Fit preprocessing scalers and Isolation Forest strictly on X_train."""
        self.feature_names = list(X_train.columns)
        X_imp = self.imputer.fit_transform(X_train)
        X_scaled = self.scaler.fit_transform(X_imp)
        self.model.fit(X_scaled)
        self.is_fitted = True
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute inverted and normalized behavioral anomaly score in [0, 1]."""
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet!")

        X_imp = self.imputer.transform(X[self.feature_names])
        X_scaled = self.scaler.transform(X_imp)
        
        # Invert score_samples so higher values = higher anomaly risk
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
                    "contamination": str(self.config.contamination),
                    "random_state": self.config.random_state,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> BehavioralIsolationForestModel:
        """Load serialized model artifact."""
        path = Path(model_dir)
        artifact_file = path / "model.pkl" if (path / "model.pkl").exists() else path / "behavioral_isolation_forest" / "model.pkl"
        
        with open(artifact_file, "rb") as f:
            data = pickle.load(f)

        instance = cls(config=data["config"], version=data["version"])
        instance.imputer = data["imputer"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        instance.feature_names = data["feature_names"]
        instance.is_fitted = True
        return instance
