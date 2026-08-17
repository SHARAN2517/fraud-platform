"""Configuration parameters for Explainability & SHAP Subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class TreeSHAPConfig:
    """Settings for TreeSHAP calculation and attribution extraction."""
    top_k_features: int = 8
    model_output_space: str = "probability"  # "probability" or "raw_margin"
    validate_shap_identity: bool = True
    identity_tolerance: float = 1e-4


@dataclass
class ExplanationConfig:
    """Master configuration for Phase 9 Explainability Subsystem."""
    dataset_path: str = "data/datasets/dev_1k"
    models_dir: str = "models"
    output_dir: str = "models/phase9"
    random_seed: int = 42
    top_k_reasons: int = 5
    shap_config: TreeSHAPConfig = field(default_factory=TreeSHAPConfig)
