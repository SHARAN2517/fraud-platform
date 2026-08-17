"""XGBoost primary supervised transaction model with scale_pos_weight and early stopping."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.config import XGBoostConfig
from src.models.transaction_model.base import BaseTransactionModel


class XGBoostTransactionModel(BaseTransactionModel):
    """Primary supervised gradient-boosted tree model for fraud detection."""

    def __init__(
        self,
        config: XGBoostConfig | None = None,
        version: str = "1.0",
    ) -> None:
        super().__init__(name="xgboost", version=version)
        self.config = config or XGBoostConfig()
        self.model: Optional[xgb.XGBClassifier] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,
        eval_set: Optional[tuple[pd.DataFrame, np.ndarray]] = None,
    ) -> XGBoostTransactionModel:
        """Fit XGBoost model with class imbalance handling and validation monitoring."""
        if y_train is None:
            raise ValueError("Supervised XGBoost requires y_train labels!")

        self.feature_names = list(X_train.columns)
        n_pos = int(np.sum(y_train))
        n_neg = len(y_train) - n_pos
        scale_pos = self.config.scale_pos_weight or (float(n_neg / n_pos) if n_pos > 0 else 1.0)

        self.model = xgb.XGBClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            scale_pos_weight=scale_pos,
            eval_metric=self.config.eval_metric,
            random_state=self.config.random_state,
            early_stopping_rounds=self.config.early_stopping_rounds if eval_set is not None else None,
            tree_method="hist",
        )

        if eval_set is not None:
            X_val, y_val = eval_set
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)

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
        """Extract native gain and weight feature importance."""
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

        artifact_file = out_path / "model.json"
        if self.model:
            self.model.save_model(str(artifact_file))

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
                    "learning_rate": self.config.learning_rate,
                    "subsample": self.config.subsample,
                    "colsample_bytree": self.config.colsample_bytree,
                    "random_state": self.config.random_state,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> XGBoostTransactionModel:
        """Load serialized model artifact."""
        model_path = Path(model_dir)
        artifact_file = model_path / "model.json" if (model_path / "model.json").exists() else model_path / "xgboost" / "model.json"
        meta_file = model_path / "metadata.json" if (model_path / "metadata.json").exists() else model_path / "xgboost" / "metadata.json"

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(version=meta.get("version", "1.0"))
        instance.feature_names = meta.get("feature_names", [])
        instance.model = xgb.XGBClassifier()
        instance.model.load_model(str(artifact_file))
        instance.is_fitted = True
        return instance
