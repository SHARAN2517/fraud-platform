"""Feature engineering pipeline — transforms raw events into ML-ready features.

Shared between training and serving to prevent train/serve skew.
Implemented in Phase 3.

Exports:
- FeatureConfig, WindowConfig: Configuration dataclasses
- FeatureMetadata, FeatureRegistry: Feature catalog, versioning, and lineage
- Phase2DataLoader, Phase2DataContainer: Point-in-time raw data loader
- FeatureExtractor: Core point-in-time feature extraction engine
- FeatureValidator, FeatureValidationReport: Feature quality and distribution checks
- FeaturePipeline: End-to-end extraction and export pipeline
"""

from src.features.config import FeatureConfig, WindowConfig
from src.features.extractor import FeatureExtractor
from src.features.loader import Phase2DataContainer, Phase2DataLoader
from src.features.pipeline import FeaturePipeline
from src.features.registry import FeatureMetadata, FeatureRegistry
from src.features.validation import FeatureQualitySummary, FeatureValidationReport, FeatureValidator

__all__ = [
    "FeatureConfig",
    "FeatureExtractor",
    "FeatureMetadata",
    "FeaturePipeline",
    "FeatureQualitySummary",
    "FeatureRegistry",
    "FeatureValidationReport",
    "FeatureValidator",
    "Phase2DataContainer",
    "Phase2DataLoader",
    "WindowConfig",
]
