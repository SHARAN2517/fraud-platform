"""Configuration settings for Phase 8 Multi-Signal Risk Fusion Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class FusionThresholdConfig:
    """Threshold boundaries for dynamic friction decision router."""
    allow_max_score: float = 300.0        # R < 300 -> ALLOW
    step_up_max_score: float = 600.0      # 300 <= R < 600 -> STEP_UP_2FA
    review_max_score: float = 800.0       # 600 <= R < 800 -> MANUAL_REVIEW
    # R >= 800 -> DECLINE


@dataclass
class StackerConfig:
    """Hyperparameters for pattern-aware meta-stacker."""
    model_type: str = "xgboost"          # xgboost, logistic_regression, lightgbm
    learning_rate: float = 0.05
    max_depth: int = 3
    n_estimators: int = 80
    random_seed: int = 42


@dataclass
class Phase8Config:
    """Master configuration for Phase 8 Multi-Signal Risk Fusion Subsystem."""
    dataset_path: str = "data/datasets/dev_1k"
    output_dir: str = "models/phase8"
    random_seed: int = 42
    calibration_method: str = "isotonic"  # isotonic or sigmoid (Platt)
    scale_factor: float = 1000.0          # Scale R to [0, 1000]
    thresholds: FusionThresholdConfig = field(default_factory=FusionThresholdConfig)
    stacker: StackerConfig = field(default_factory=StackerConfig)
