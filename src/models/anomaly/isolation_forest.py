"""Unsupervised Isolation Forest anomaly detector for label-free transaction risk scoring."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from src.models.config import IsolationForestConfig
from src.models.transaction_model.base import BaseTransactionModel


class IsolationForestAnomalyModel(BaseTransactionModel):
    """Unsupervised anomaly model fitted strictly on feature matrix X without labels."""

    def __init__(
        self,
        config: IsolationForestConfig | None = None,
        version: str = "1.0",
    ) -> None:
        super().__init__(name="isolation_forest", version=version)
        self.config = config or IsolationForestConfig()
        self.imputer: SimpleImputer = SimpleImputer(strategy="median")
        self.model: IsolationForest = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            random_state=self.config.random_state,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,  # Explicitly ignored to enforce label-free learning
        eval_set: Optional[tuple[pd.DataFrame, np.ndarray]] = None,
    ) -> IsolationForestAnomalyModel:
        """Fit Isolation Forest on X_train ONLY without label information."""
        self.feature_names = list(X_train.columns)
        X_imp = self.imputer.fit_transform(X_train)
        self.model.fit(X_imp)
        self.is_fitted = True
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Generate inverted anomaly score where higher = more anomalous / suspicious."""
        self.validate_features(X)
        X_imp = self.imputer.transform(X)
        # score_samples returns opposite of anomaly score (lower = more abnormal)
        # We negate and normalize so higher values represent higher anomaly risk
        raw_scores = -self.model.score_samples(X_imp)
        # Min-max scale scores to [0, 1] range for unified ranking comparison
        min_s = float(np.min(raw_scores))
        max_s = float(np.max(raw_scores))
        if max_s > min_s:
            norm_scores = (raw_scores - min_s) / (max_s - min_s)
        else:
            norm_scores = np.zeros_like(raw_scores)
        return norm_scores

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return normalized anomaly score (Note: unsupervised score, not calibrated probability)."""
        return self.predict_score(X)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Isolation Forest does not expose native feature importance."""
        return None

    def save(self, output_dir: str | Path) -> Path:
        """Serialize model artifact and metadata."""
        out_path = Path(output_dir) / self.name
        out_path.mkdir(parents=True, exist_ok=True)

        artifact_file = out_path / "model.pkl"
        with open(artifact_file, "wb") as f:
            pickle.dump({
                "imputer": self.imputer,
                "model": self.model,
                "feature_names": self.feature_names,
                "config": self.config,
                "version": self.version,
            }, f)

        meta_file = out_path / "metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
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
    def load(cls, model_dir: str | Path) -> IsolationForestAnomalyModel:
        """Load serialized model artifact."""
        model_path = Path(model_dir)
        artifact_file = model_path / "model.pkl" if (model_path / "model.pkl").exists() else model_path / "isolation_forest" / "model.pkl"

        with open(artifact_file, "rb") as f:
            data = pickle.load(f)

        instance = cls(config=data["config"], version=data["version"])
        instance.imputer = data["imputer"]
        instance.model = data["model"]
        instance.feature_names = data["feature_names"]
        instance.is_fitted = True
        return instance
