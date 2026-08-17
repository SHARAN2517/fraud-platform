"""Configuration and hyperparameter specifications for transaction ML models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class CostScenario:
    """Cost configuration for decision optimization."""
    name: str
    fp_cost: float
    fn_cost: float
    description: str


@dataclass
class LogisticRegressionConfig:
    """Hyperparameters for Logistic Regression baseline."""
    C: float = 1.0
    max_iter: int = 1000
    class_weight: str = "balanced"
    solver: str = "lbfgs"
    random_state: int = 42


@dataclass
class XGBoostConfig:
    """Hyperparameters for primary XGBoost model."""
    n_estimators: int = 200
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    scale_pos_weight: Optional[float] = None  # None -> auto compute from N_neg / N_pos
    early_stopping_rounds: int = 20
    eval_metric: str = "aucpr"
    random_state: int = 42


@dataclass
class LightGBMConfig:
    """Hyperparameters for comparative LightGBM model."""
    n_estimators: int = 200
    max_depth: int = 5
    num_leaves: int = 31
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    scale_pos_weight: Optional[float] = None  # None -> auto compute
    random_state: int = 42


@dataclass
class IsolationForestConfig:
    """Hyperparameters for unsupervised Isolation Forest anomaly model."""
    n_estimators: int = 200
    contamination: str | float = "auto"
    max_samples: str | float = "auto"
    random_state: int = 42


@dataclass
class ModelEvaluationConfig:
    """Global configuration for model training, thresholding, and evaluation."""
    random_seed: int = 42
    review_capacities: list[float] = field(default_factory=lambda: [0.01, 0.02, 0.05, 0.10])
    cost_scenarios: list[CostScenario] = field(default_factory=lambda: [
        CostScenario("Scenario_A", fp_cost=1.0, fn_cost=10.0, description="High cost of missed fraud (FP=1, FN=10)"),
        CostScenario("Scenario_B", fp_cost=5.0, fn_cost=10.0, description="Moderate friction penalty (FP=5, FN=10)"),
        CostScenario("Scenario_C", fp_cost=10.0, fn_cost=10.0, description="Equal friction and loss cost (FP=10, FN=10)"),
    ])
    output_dir: str = "models/phase4"
    dataset_path: str = "data/datasets/dev_1k"

    # Sub-configs
    logistic: LogisticRegressionConfig = field(default_factory=LogisticRegressionConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    isolation_forest: IsolationForestConfig = field(default_factory=IsolationForestConfig)
