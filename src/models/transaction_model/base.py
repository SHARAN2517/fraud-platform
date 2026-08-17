"""Abstract base class interface for all transaction-level ML models."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


class BaseTransactionModel(ABC):
    """Abstract base class defining the contract for transaction models."""

    def __init__(self, name: str, version: str = "1.0") -> None:
        self.name = name
        self.version = version
        self.feature_names: list[str] = []
        self.is_fitted: bool = False

    def validate_features(self, X: pd.DataFrame) -> None:
        """Enforce strict feature schema compatibility."""
        if not self.feature_names:
            return
        if list(X.columns) != self.feature_names:
            missing = set(self.feature_names) - set(X.columns)
            extra = set(X.columns) - set(self.feature_names)
            raise ValueError(
                f"Feature matrix columns do not match model expectation!\n"
                f"Missing: {missing}\nExtra: {extra}\n"
                f"Expected {len(self.feature_names)} features in order."
            )

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,
        eval_set: Optional[tuple[pd.DataFrame, np.ndarray]] = None,
    ) -> BaseTransactionModel:
        """Fit model on training data."""
        pass

    @abstractmethod
    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Generate continuous anomaly/risk score (higher = more suspicious)."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate calibrated fraud probability in [0, 1]."""
        pass

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Generate binary fraud decisions (0 = legit, 1 = fraud) at specified threshold."""
        scores = self.predict_score(X)
        return (scores >= threshold).astype(int)

    @abstractmethod
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Extract native feature importance table sorted descending."""
        pass

    @abstractmethod
    def save(self, output_dir: str | Path) -> Path:
        """Serialize model artifact and metadata to disk."""
        pass

    @classmethod
    @abstractmethod
    def load(cls, model_dir: str | Path) -> BaseTransactionModel:
        """Deserialize model artifact and metadata from disk."""
        pass
