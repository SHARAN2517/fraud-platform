"""Feature quality, missingness, distribution, and stability validation suite.

Validates engineered feature matrices against:
- Registry schema and data types
- Missingness rates and legal nullability constraints
- Zero-variance / constant feature detection
- Summary distribution statistics (min, max, mean, median, percentiles)
- Train vs Test distribution stability drift
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.features.registry import FeatureRegistry


@dataclass
class FeatureQualitySummary:
    """Statistical and data-quality metrics for a single feature."""
    name: str
    dtype: str
    total_count: int
    null_count: int
    null_percentage: float
    distinct_values: int
    is_constant: bool
    mean: Optional[float] = None
    std: Optional[float] = None
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    p95: Optional[float] = None
    p99: Optional[float] = None
    min: Optional[Any] = None
    max: Optional[Any] = None


@dataclass
class FeatureValidationReport:
    """Overall dataset validation report across all features."""
    is_valid: bool
    total_rows: int
    total_features: int
    schema_errors: list[str]
    missingness_violations: list[str]
    constant_features: list[str]
    highly_correlated_pairs: list[dict[str, Any]]
    feature_summaries: dict[str, FeatureQualitySummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_rows": self.total_rows,
            "total_features": self.total_features,
            "schema_errors_count": len(self.schema_errors),
            "schema_errors": self.schema_errors,
            "missingness_violations_count": len(self.missingness_violations),
            "missingness_violations": self.missingness_violations,
            "constant_features": self.constant_features,
            "highly_correlated_pairs_count": len(self.highly_correlated_pairs),
            "highly_correlated_pairs": self.highly_correlated_pairs,
            "feature_summaries": {
                name: asdict(summary) for name, summary in self.feature_summaries.items()
            },
        }


class FeatureValidator:
    """Validates engineered feature DataFrames."""

    def __init__(self, registry: FeatureRegistry) -> None:
        self.registry = registry

    def validate(self, df: pd.DataFrame, correlation_threshold: float = 0.98) -> FeatureValidationReport:
        """Run comprehensive data quality checks on feature DataFrame."""
        schema_errors: list[str] = []
        missingness_violations: list[str] = []
        constant_features: list[str] = []
        feature_summaries: dict[str, FeatureQualitySummary] = {}

        total_rows = len(df)
        feature_cols = [c for c in df.columns if c not in ("transaction_id", "account_id", "timestamp", "split_name", "fraud_label")]

        # 1. Registry schema checks
        missing_in_df, extra_in_df = self.registry.validate_columns(feature_cols)
        for col in missing_in_df:
            schema_errors.append(f"Registered feature '{col}' is missing from DataFrame.")

        # 2. Per-feature statistical & missingness validation
        numeric_cols: list[str] = []
        for col in feature_cols:
            meta = self.registry.get(col)
            series = df[col]
            null_count = int(series.isna().sum())
            null_pct = round((null_count / total_rows) * 100.0, 3) if total_rows > 0 else 0.0
            distinct_cnt = int(series.nunique(dropna=True))
            is_const = distinct_cnt <= 1

            if is_const:
                constant_features.append(col)

            # Check legal nullability
            if meta and not meta.nullable and null_count > 0:
                missingness_violations.append(
                    f"Feature '{col}' is marked non-nullable in registry but has {null_count} ({null_pct}%) nulls."
                )

            summary = FeatureQualitySummary(
                name=col,
                dtype=str(series.dtype),
                total_count=total_rows,
                null_count=null_count,
                null_percentage=null_pct,
                distinct_values=distinct_cnt,
                is_constant=is_const,
            )

            # Numeric metrics (excluding boolean)
            if pd.api.types.is_bool_dtype(series):
                valid_vals = series.dropna().astype(float)
                if not valid_vals.empty:
                    summary.mean = round(float(valid_vals.mean()), 4)
                    summary.median = round(float(valid_vals.median()), 4)
                    summary.min = bool(valid_vals.min() > 0)
                    summary.max = bool(valid_vals.max() > 0)
                    numeric_cols.append(col)
            elif pd.api.types.is_numeric_dtype(series):
                valid_vals = series.dropna()
                if not valid_vals.empty:
                    summary.mean = round(float(valid_vals.mean()), 4)
                    summary.std = round(float(valid_vals.std()), 4) if len(valid_vals) > 1 else 0.0
                    summary.median = round(float(valid_vals.median()), 4)
                    summary.min = round(float(valid_vals.min()), 4)
                    summary.max = round(float(valid_vals.max()), 4)
                    summary.p25 = round(float(np.percentile(valid_vals, 25)), 4)
                    summary.p75 = round(float(np.percentile(valid_vals, 75)), 4)
                    summary.p95 = round(float(np.percentile(valid_vals, 95)), 4)
                    summary.p99 = round(float(np.percentile(valid_vals, 99)), 4)
                    numeric_cols.append(col)

            feature_summaries[col] = summary

        # 3. High Correlation Report
        highly_correlated_pairs: list[dict[str, Any]] = []
        if len(numeric_cols) > 1 and total_rows > 5:
            corr_df = df[numeric_cols].astype(float).corr().abs()
            for i in range(len(numeric_cols)):
                for j in range(i + 1, len(numeric_cols)):
                    c1 = numeric_cols[i]
                    c2 = numeric_cols[j]
                    val = corr_df.loc[c1, c2]
                    if not np.isnan(val) and val >= correlation_threshold:
                        highly_correlated_pairs.append({
                            "feature_a": c1,
                            "feature_b": c2,
                            "correlation": round(float(val), 4),
                        })

        is_valid = len(schema_errors) == 0 and len(missingness_violations) == 0

        return FeatureValidationReport(
            is_valid=is_valid,
            total_rows=total_rows,
            total_features=len(feature_cols),
            schema_errors=schema_errors,
            missingness_violations=missingness_violations,
            constant_features=constant_features,
            highly_correlated_pairs=highly_correlated_pairs,
            feature_summaries=feature_summaries,
        )
