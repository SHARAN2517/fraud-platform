"""Multi-modal probability calibration mapping raw anomaly scores to posterior probabilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


class ModalityScoreCalibrator:
    """Calibrates continuous anomaly scores from an individual modality into P(fraud | signal)."""

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method.lower()
        self.calibrator: Any = None
        self.is_fitted: bool = False

    def fit(self, raw_scores: np.ndarray, y_train: np.ndarray) -> ModalityScoreCalibrator:
        """Fit calibration curve strictly on training data."""
        X = np.asarray(raw_scores, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(y_train, dtype=int)

        if self.method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.calibrator.fit(X.ravel(), y)
        elif self.method in ("sigmoid", "platt", "logistic"):
            self.calibrator = LogisticRegression(C=1.0, solver="lbfgs")
            self.calibrator.fit(X, y)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self.is_fitted = True
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        """Transform raw anomaly scores into calibrated posterior probabilities in [0, 1]."""
        if not self.is_fitted:
            raise ValueError("Calibrator is not fitted!")

        X = np.asarray(raw_scores, dtype=np.float64).reshape(-1, 1)

        if self.method == "isotonic":
            probs = self.calibrator.predict(X.ravel())
        else:
            probs = self.calibrator.predict_proba(X)[:, 1]

        return np.clip(np.nan_to_num(probs, nan=0.5), 0.0, 1.0)


class MultiSignalCalibrator:
    """Orchestrates multi-modal calibration across all 7 modality streams."""

    MODALITIES = [
        "p4_xgb",
        "p5_behav_if",
        "p5_lstm_ae",
        "p6_graph_if",
        "p6_composite",
        "p7_graphsage",
        "p7_gat",
    ]

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self.calibrators: Dict[str, ModalityScoreCalibrator] = {
            m: ModalityScoreCalibrator(method=method) for m in self.MODALITIES
        }
        self.brier_scores_val: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, raw_matrix: np.ndarray, y_train: np.ndarray) -> MultiSignalCalibrator:
        """Fit calibrators for each modality column strictly on training set."""
        for i, mod_name in enumerate(self.MODALITIES):
            col_scores = raw_matrix[:, i]
            self.calibrators[mod_name].fit(col_scores, y_train)

        self.is_fitted = True
        return self

    def evaluate_on_val(self, val_raw_matrix: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
        """Compute Brier calibration score on validation split."""
        calibrated = self.transform(val_raw_matrix)
        for i, mod_name in enumerate(self.MODALITIES):
            brier = float(brier_score_loss(y_val, calibrated[:, i]))
            self.brier_scores_val[mod_name] = round(brier, 5)
        return self.brier_scores_val

    def transform(self, raw_matrix: np.ndarray) -> np.ndarray:
        """Transform full [N, 7] raw score matrix into [N, 7] calibrated probability matrix."""
        if not self.is_fitted:
            raise ValueError("MultiSignalCalibrator is not fitted!")

        out_cols = []
        for i, mod_name in enumerate(self.MODALITIES):
            col_scores = raw_matrix[:, i]
            cal_col = self.calibrators[mod_name].transform(col_scores)
            out_cols.append(cal_col)

        return np.column_stack(out_cols)

    def save(self, output_dir: str | Path) -> Path:
        """Persist calibrator artifacts to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        with open(out / "calibrators.pkl", "wb") as f:
            pickle.dump(self.calibrators, f)

        with open(out / "calibration_metrics.json", "w", encoding="utf-8") as f:
            json.dump({
                "method": self.method,
                "modalities": self.MODALITIES,
                "brier_scores_val": self.brier_scores_val,
            }, f, indent=2)

        return out

    @classmethod
    def load(cls, input_dir: str | Path) -> MultiSignalCalibrator:
        """Load persisted calibrators from disk."""
        path = Path(input_dir)
        with open(path / "calibration_metrics.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(method=meta.get("method", "isotonic"))
        with open(path / "calibrators.pkl", "rb") as f:
            instance.calibrators = pickle.load(f)

        instance.brier_scores_val = meta.get("brier_scores_val", {})
        instance.is_fitted = True
        return instance
