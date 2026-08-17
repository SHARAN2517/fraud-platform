"""Ablation study engine for sequence length and behavioral representation modalities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.models.behavioral.config import Phase5Config
from src.models.behavioral.lstm_autoencoder import LSTMSequenceAutoencoder
from src.models.behavioral.sequence_dataset import BehavioralSequenceLoader, PreparedBehavioralDataset
from src.models.metrics import compute_metrics
from src.models.threshold import ThresholdOptimizer


@dataclass
class SequenceLengthAblationResult:
    """Detection performance under a specific sequence length N."""
    sequence_length: int
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    operating_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BehavioralRepresentationAblationResult:
    """Detection performance across different behavioral feature modalities."""
    modality_name: str
    description: str
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    pr_auc_delta_from_full: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BehavioralAblationEngine:
    """Executes sequence length and modality ablation experiments."""

    def __init__(self, dataset_path: str | Path, config: Phase5Config | None = None) -> None:
        self.dataset_path = Path(dataset_path)
        self.config = config or Phase5Config()

    def run_sequence_length_ablation(self) -> list[SequenceLengthAblationResult]:
        """Evaluate LSTM Autoencoder performance across N in [5, 10, 25, 50]."""
        results: list[SequenceLengthAblationResult] = []

        for seq_len in self.config.sequence_length_options:
            loader = BehavioralSequenceLoader(self.dataset_path, sequence_length=seq_len)
            ds = loader.load_and_extract()

            model = LSTMSequenceAutoencoder(
                vocab_size=len(ds.vocabulary),
                num_features=len(ds.numerical_feature_names),
                config=self.config.lstm_autoencoder,
            )
            model.fit(ds.train)

            # Validation threshold optimization
            val_scores = model.predict_score(ds.val)
            opt = ThresholdOptimizer()
            thresh_res = opt.optimize_f1(ds.val.y, val_scores)
            chosen_thresh = thresh_res.optimal_threshold

            # Test evaluation
            test_scores = model.predict_score(ds.test)
            test_rep = compute_metrics(ds.test.y, test_scores, split_name="test", threshold=chosen_thresh)

            results.append(SequenceLengthAblationResult(
                sequence_length=seq_len,
                pr_auc=test_rep.pr_auc,
                roc_auc=test_rep.roc_auc,
                precision=test_rep.precision,
                recall=test_rep.recall,
                f1=test_rep.f1,
                operating_threshold=chosen_thresh,
            ))

        return results
