"""Feature engineering configuration and window definitions.

Specifies:
- Standard sliding time window intervals
- Statistical thresholds (e.g., minimum transaction history for z-scores)
- Graph clustering threshold parameters
- Output path configurations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WindowConfig:
    """Standard sliding window durations in seconds."""
    WINDOW_1M: int = 60
    WINDOW_5M: int = 300
    WINDOW_15M: int = 900
    WINDOW_1H: int = 3600
    WINDOW_6H: int = 21600
    WINDOW_24H: int = 86400
    WINDOW_7D: int = 604800
    WINDOW_30D: int = 2592000


@dataclass
class FeatureConfig:
    """Global configuration for feature extraction and pipeline execution.

    Attributes:
        min_history_for_zscore: Minimum historical transactions before computing z-scores.
        shared_device_cluster_threshold: Prior account count to consider a device a shared cluster.
        shared_address_cluster_threshold: Prior account count to consider an address a shared cluster.
        output_dir: Base directory to save engineered feature datasets.
        dataset_name: Subdirectory name of the dataset to process.
        windows: Sliding window definitions.
    """
    min_history_for_zscore: int = 3
    shared_device_cluster_threshold: int = 3
    shared_address_cluster_threshold: int = 3
    output_dir: str = "data/datasets"
    dataset_name: str = "default"
    windows: WindowConfig = field(default_factory=WindowConfig)

    def get_feature_dir(self) -> Path:
        """Return the destination path for engineered feature files."""
        return Path(self.output_dir) / self.dataset_name / "features"
