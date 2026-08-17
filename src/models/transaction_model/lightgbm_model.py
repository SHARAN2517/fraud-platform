"""LightGBM comparative boosted tree model for fraud detection."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.config import LightGBMConfig
from src.models.transaction_model.base import BaseTransactionModel


class LightGBMTransactionModel(BaseTransactionModel):
    """Comparative leaf-wise gradient-boosted tree model for fraud detection."""

    def __init__(
        self,
        config: LightGBMConfig | None = None,
        version: str = "1.0",
    ) -> None:
        super().__init__(name="lightgbm", version=version)
        self.config = config or LightGBMConfig()
        self.model: Optional[lgb.LGBMClassifier] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,
        eval_set: Optional[tuple[pd.DataFrame, np.ndarray]] = None,
    ) -> LightGBMTransactionModel:
        """Fit LightGBM model on training data."""
        if y_train is None:
            raise ValueError("Supervised LightGBM requires y_train labels!")

        self.feature_names = list(X_train.columns)
        n_pos = int(np.sum(y_train))
        n_neg = len(y_train) - n_pos
        scale_pos = self.config.scale_pos_weight or (float(n_neg / n_pos) if n_pos > 0 else 1.0)

        self.model = lgb.LGBMClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            num_leaves=self.config.num_leaves,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            scale_pos_weight=scale_pos,
            random_state=self.config.random_state,
            verbose=-1,
        )

        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Return continuous fraud probability score."""
        self.validate_features(X)
        if not self.is_fitted or self.model is None:
            raise ValueError("Model is not fitted yet!")
        return self.model.predict_proba(X)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return fraud probability in [0, 1]."""
        return self.predict_score(X)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Extract native split feature importance."""
        if not self.is_fitted or self.model is None:
            return None

        importances = self.model.feature_importances_
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        return df_imp

    def save(self, output_dir: str | Path) -> Path:
        """Serialize model artifact and metadata."""
        out_path = Path(output_dir) / self.name
        out_path.mkdir(parents=True, exist_ok=True)

        artifact_file = out_path / "model.txt"
        if self.model:
            self.model.booster_.save_model(str(artifact_file))

        meta_file = out_path / "metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({
                "model_name": self.name,
                "version": self.version,
                "feature_count": len(self.feature_names),
                "feature_names": self.feature_names,
                "config": {
                    "n_estimators": self.config.n_estimators,
                    "max_depth": self.config.max_depth,
                    "num_leaves": self.config.num_leaves,
                    "learning_rate": self.config.learning_rate,
                    "random_state": self.config.random_state,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> LightGBMTransactionModel:
        """Load serialized model artifact."""
        model_path = Path(model_dir)
        artifact_file = model_path / "model.txt" if (model_path / "model.txt").exists() else model_path / "lightgbm" / "model.txt"
        meta_file = model_path / "metadata.json" if (model_path / "metadata.json").exists() else model_path / "lightgbm" / "metadata.json"

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(version=meta.get("version", "1.0"))
        instance.feature_names = meta.get("feature_names", [])
        booster = lgb.Booster(model_file=str(artifact_file))
        instance.model = lgb.LGBMClassifier()
        instance.model._Booster = booster
        instance.model.fitted_ = True
        instance.is_fitted = True
        return instance
