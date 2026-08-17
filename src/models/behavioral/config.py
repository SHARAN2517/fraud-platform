"""Configuration dataclasses and hyperparameter specifications for Phase 5 Behavioral ML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class VocabularyConfig:
    """Configuration for event vocabulary and special tokens."""
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"
    min_freq: int = 1


@dataclass
class BehavioralBaselineConfig:
    """Parameters for historical statistical baseline estimation."""
    min_history_events: int = 3
    min_history_txns: int = 2
    rolling_window_days: int = 30
    decay_half_life_days: float = 7.0
    epsilon: float = 1e-6


@dataclass
class BehavioralAnomalyConfig:
    """Hyperparameters for unsupervised behavioral Isolation Forest."""
    n_estimators: int = 150
    contamination: str | float = "auto"
    max_samples: str | float = "auto"
    random_state: int = 42


@dataclass
class LSTMAutoencoderConfig:
    """Architecture and training hyperparameters for LSTM Sequence Autoencoder."""
    embedding_dim: int = 16
    hidden_dim: int = 32
    latent_dim: int = 16
    num_layers: int = 1
    dropout: float = 0.1
    learning_rate: float = 0.003
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 25
    random_seed: int = 42
    device: str = "cpu"


@dataclass
class Phase5Config:
    """Global configuration for Phase 5 Behavioral ML experiments."""
    random_seed: int = 42
    sequence_length: int = 20  # Default rolling sequence length N
    sequence_length_options: list[int] = field(default_factory=lambda: [5, 10, 25, 50])
    lead_time_minutes: list[int] = field(default_factory=lambda: [60, 30, 10, 5, 0])
    dataset_path: str = "data/datasets/dev_1k"
    output_dir: str = "models/phase5"

    vocabulary: VocabularyConfig = field(default_factory=VocabularyConfig)
    baseline: BehavioralBaselineConfig = field(default_factory=BehavioralBaselineConfig)
    anomaly: BehavioralAnomalyConfig = field(default_factory=BehavioralAnomalyConfig)
    lstm_autoencoder: LSTMAutoencoderConfig = field(default_factory=LSTMAutoencoderConfig)
