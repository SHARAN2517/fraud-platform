"""Model registry and experiment tracking for Phase 4 transaction models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
import json
from pathlib import Path
from typing import Any, Optional


@dataclass
class ExperimentMetadata:
    """Standardized machine-readable experiment record."""
    experiment_id: str
    model_name: str
    model_version: str
    dataset_name: str
    feature_registry_version: str
    feature_count: int
    train_split_rows: int
    validation_split_rows: int
    test_split_rows: int
    drift_split_rows: int
    random_seed: int
    hyperparameters: dict[str, Any]
    optimal_threshold: float
    validation_pr_auc: float
    test_pr_auc: float
    test_roc_auc: float
    test_precision: float
    test_recall: float
    test_f1: float
    drift_pr_auc: float
    drift_pr_auc_delta: float
    training_time_seconds: float
    inference_latency_ms: float
    timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelExperimentTracker:
    """Manages experiment metadata and comparison summaries."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.exp_dir = self.output_dir / "experiments"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.experiments: list[ExperimentMetadata] = []

    def log_experiment(self, exp: ExperimentMetadata) -> None:
        """Add experiment record and write to disk."""
        self.experiments.append(exp)
        exp_file = self.exp_dir / f"{exp.experiment_id}.json"
        with open(exp_file, "w", encoding="utf-8") as f:
            json.dump(exp.to_dict(), f, indent=2)

    def save_comparison_summary(self, comparison_data: dict[str, Any]) -> None:
        """Save overall model comparison table JSON."""
        summary_file = self.exp_dir / "comparison.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(comparison_data, f, indent=2)

    def save_ablation_summary(self, ablation_data: dict[str, Any]) -> None:
        """Save feature ablation experiment summary JSON."""
        abl_file = self.exp_dir / "ablation.json"
        with open(abl_file, "w", encoding="utf-8") as f:
            json.dump(ablation_data, f, indent=2)

    def save_drift_summary(self, drift_data: dict[str, Any]) -> None:
        """Save drift degradation analysis summary JSON."""
        drift_file = self.exp_dir / "drift.json"
        with open(drift_file, "w", encoding="utf-8") as f:
            json.dump(drift_data, f, indent=2)
