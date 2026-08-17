"""Configuration for scientific research and empirical evaluation benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class CostModelConfig:
    """Operational business cost parameters."""
    cost_fn: float = 500.0       # Cost of missed fraud (chargeback + loss)
    cost_fp: float = 50.0        # Cost of false decline / user insult
    cost_stepup: float = 2.0     # Friction cost of 2FA SMS/OTP challenge
    cost_review: float = 15.0    # Analyst investigation cost per case


@dataclass
class BootstrapConfig:
    """Settings for stratified paired bootstrap statistical testing."""
    n_resamples: int = 1000
    confidence_level: float = 0.95
    random_seed: int = 42


@dataclass
class EvaluationConfig:
    """Master configuration for the empirical research evaluation."""
    dataset_path: str = "data/datasets/dev_1k"
    models_dir: str = "models"
    output_dir: str = "models/research_evaluation"
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
