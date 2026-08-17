"""Logistic Regression baseline transaction model with balanced class weighting."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.models.config import LogisticRegressionConfig
from src.models.transaction_model.base import BaseTransactionModel


class LogisticRegressionModel(BaseTransactionModel):
    """Interpretable linear baseline classifier for fraud detection."""

    def __init__(
        self,
        config: LogisticRegressionConfig | None = None,
        version: str = "1.0",
    ) -> None:
        super().__init__(name="logistic_regression", version=version)
        self.config = config or LogisticRegressionConfig()
        self.imputer: SimpleImputer = SimpleImputer(strategy="median")
        self.scaler: StandardScaler = StandardScaler()
        self.model: LogisticRegression = LogisticRegression(
            C=self.config.C,
            max_iter=self.config.max_iter,
            class_weight=self.config.class_weight,
            solver=self.config.solver,
            random_state=self.config.random_state,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,
        eval_set: Optional[tuple[pd.DataFrame, np.ndarray]] = None,
    ) -> LogisticRegressionModel:
        """Fit preprocessing scalers and Logistic Regression weights on train set."""
        if y_train is None:
            raise ValueError("Supervised LogisticRegression requires y_train labels!")

        self.feature_names = list(X_train.columns)
        X_imp = self.imputer.fit_transform(X_train)
        X_scaled = self.scaler.fit_transform(X_imp)
        self.model.fit(X_scaled, y_train)
        self.is_fitted = True
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Return continuous fraud probability score."""
        self.validate_features(X)
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return fraud probability in [0, 1]."""
        return self.predict_score(X)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Extract magnitude of standardized logistic regression coefficients."""
        if not self.is_fitted:
            return None
        coefs = self.model.coef_[0]
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "importance": np.abs(coefs),
            "raw_coefficient": coefs,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        return df_imp

    def save(self, output_dir: str | Path) -> Path:
        """Serialize model artifact and metadata."""
        out_path = Path(output_dir) / self.name
        out_path.mkdir(parents=True, exist_ok=True)

        artifact_file = out_path / "model.pkl"
        with open(artifact_file, "wb") as f:
            pickle.dump({
                "imputer": self.imputer,
                "scaler": self.scaler,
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
                    "C": self.config.C,
                    "class_weight": self.config.class_weight,
                    "max_iter": self.config.max_iter,
                    "random_state": self.config.random_state,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> LogisticRegressionModel:
        """Load serialized model artifact."""
        model_path = Path(model_dir)
        artifact_file = model_path / "model.pkl" if (model_path / "model.pkl").exists() else model_path / "logistic_regression" / "model.pkl"

        with open(artifact_file, "rb") as f:
            data = pickle.load(f)

        instance = cls(config=data["config"], version=data["version"])
        instance.imputer = data["imputer"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        instance.feature_names = data["feature_names"]
        instance.is_fitted = True
        return instance
