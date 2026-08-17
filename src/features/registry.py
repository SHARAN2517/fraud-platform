"""Feature registry defining metadata, lineage, data types, and versions for all engineered features.

Serves as the central contract between the feature engineering pipeline,
downstream ML training, SHAP explainability, and SOC intelligence.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class FeatureMetadata:
    """Complete metadata descriptor and lineage for a single feature.

    Attributes:
        name: Unique identifier of the feature.
        description: Plain-text explanation of the feature's business / risk meaning.
        dtype: Data type string ("float", "int", "bool", "str").
        family: Feature category family name.
        entity_level: Primary entity the feature describes ("transaction", "account", "device", etc.).
        window: Time window used in calculation ("current", "1m", "5m", "15m", "1h", "6h", "24h", "7d", "lifetime").
        source: Primary source table or dataset.
        source_columns: Upstream raw columns used to construct this feature (lineage tracking).
        formula: Mathematical or algorithmic specification of calculation.
        nullable: Whether this feature can legally produce null values.
        imputation_policy: Semantic interpretation of missing/null values.
        version: Version string (e.g., "1.0").
    """
    name: str
    description: str
    dtype: str
    family: str
    entity_level: str
    window: str
    source: str
    source_columns: list[str] = field(default_factory=list)
    formula: str = ""
    nullable: bool = False
    imputation_policy: str = "none"
    version: str = "1.0"


class FeatureRegistry:
    """Registry maintaining metadata for all active features."""

    def __init__(self) -> None:
        self._features: dict[str, FeatureMetadata] = {}

    def register(self, meta: FeatureMetadata) -> None:
        """Register or update a feature metadata record."""
        self._features[meta.name] = meta

    def get(self, name: str) -> Optional[FeatureMetadata]:
        """Look up feature metadata by name."""
        return self._features.get(name)

    def has(self, name: str) -> bool:
        """Check if a feature is registered."""
        return name in self._features

    def list_features(self) -> list[FeatureMetadata]:
        """Return a list of all registered features."""
        return list(self._features.values())

    def feature_names(self) -> list[str]:
        """Return all registered feature names in registration order."""
        return list(self._features.keys())

    def to_dict(self) -> dict[str, Any]:
        """Export registry as a serializable dictionary."""
        return {
            "total_features": len(self._features),
            "features": {name: asdict(meta) for name, meta in self._features.items()},
        }

    def save_json(self, path: str | Path) -> None:
        """Write the feature registry documentation to a JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def validate_columns(self, columns: list[str]) -> tuple[list[str], list[str]]:
        """Compare DataFrame columns against the registry.

        Returns (missing_in_df, undocumented_in_df).
        """
        registered = set(self._features.keys())
        actual = set(columns)
        missing_in_df = sorted(list(registered - actual))
        undocumented_in_df = sorted(list(actual - registered))
        return missing_in_df, undocumented_in_df
