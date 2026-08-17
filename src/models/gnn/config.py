"""Configuration parameters for Point-in-Time Heterogeneous GNN Subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class GNNArchitectureConfig:
    """Hyperparameters for Heterogeneous GNN layers and encoders."""
    embedding_dim: int = 64
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.20
    num_heads: int = 4  # For GAT
    activation: str = "relu"  # relu, gelu, elu
    aggr: str = "mean"  # mean, sum, max


@dataclass
class GNNTrainingConfig:
    """Training, optimization, and early-stopping parameters."""
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 0.003
    weight_decay: float = 1e-4
    patience: int = 8
    pos_weight: float = 3.0
    random_seed: int = 42


@dataclass
class EmbeddingAnalysisConfig:
    """Settings for latent space topological analysis."""
    metrics: List[str] = field(
        default_factory=lambda: ["intra_cluster_distance", "inter_cluster_distance", "silhouette_score", "nn_purity"]
    )
    k_neighbors: int = 5


@dataclass
class Phase7Config:
    """Master configuration for Phase 7 Point-in-Time Heterogeneous GNN Subsystem."""
    dataset_path: str = "data/datasets/dev_1k"
    output_dir: str = "models/phase7"
    random_seed: int = 42
    architecture: GNNArchitectureConfig = field(default_factory=GNNArchitectureConfig)
    training: GNNTrainingConfig = field(default_factory=GNNTrainingConfig)
    analysis: EmbeddingAnalysisConfig = field(default_factory=EmbeddingAnalysisConfig)
