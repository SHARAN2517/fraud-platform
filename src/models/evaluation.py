"""Comprehensive model evaluator for overall, pattern-level, cost-sensitive, and drift analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from src.models.config import CostScenario, ModelEvaluationConfig
from src.models.metrics import ModelMetricsReport, compute_metrics
from src.models.transaction_model.base import BaseTransactionModel


@dataclass
class PatternEvaluationResult:
    """Fraud detection performance for a specific synthetic fraud scenario."""
    pattern_name: str
    sample_count: int
    true_positives: int
    false_negatives: int
    recall: float
    precision: float
    is_low_support: bool  # True if n < 5 to prevent over-interpretation


@dataclass
class DriftComparisonResult:
    """Quantitative performance degradation under temporal/behavioral drift."""
    model_name: str
    test_pr_auc: float
    drift_pr_auc: float
    pr_auc_delta: float
    test_recall: float
    drift_recall: float
    recall_delta: float
    test_f1: float
    drift_f1: float
    f1_delta: float
    pattern_drift_deltas: dict[str, float]  # Pattern name -> Recall delta


@dataclass
class FullModelEvaluationSummary:
    """Complete evaluation summary for a single model across all splits and analyses."""
    model_name: str
    model_version: str
    training_time_seconds: float
    inference_latency_ms: float
    model_size_bytes: int
    validation_metrics: ModelMetricsReport
    test_metrics: ModelMetricsReport
    drift_metrics: ModelMetricsReport
    optimal_threshold: float
    test_pattern_breakdown: list[PatternEvaluationResult]
    drift_pattern_breakdown: list[PatternEvaluationResult]
    drift_comparison: DriftComparisonResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "training_time_seconds": round(self.training_time_seconds, 4),
            "inference_latency_ms": round(self.inference_latency_ms, 4),
            "model_size_bytes": self.model_size_bytes,
            "optimal_threshold": self.optimal_threshold,
            "validation_metrics": self.validation_metrics.to_dict(),
            "test_metrics": self.test_metrics.to_dict(),
            "drift_metrics": self.drift_metrics.to_dict(),
            "test_pattern_breakdown": [asdict(p) for p in self.test_pattern_breakdown],
            "drift_pattern_breakdown": [asdict(p) for p in self.drift_pattern_breakdown],
            "drift_comparison": asdict(self.drift_comparison),
        }


class ModelEvaluator:
    """Evaluates models across standard splits, fraud patterns, and drift shifts."""

    def __init__(self, config: ModelEvaluationConfig | None = None) -> None:
        self.config = config or ModelEvaluationConfig()

    def evaluate_patterns(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metadata: pd.DataFrame,
    ) -> list[PatternEvaluationResult]:
        """Evaluate detection recall and precision per individual fraud scenario."""
        results: list[PatternEvaluationResult] = []

        if "fraud_pattern" not in metadata.columns:
            return results

        patterns = [
            str(p) for p in metadata["fraud_pattern"].dropna().unique()
            if str(p) not in ("legitimate", "nan", "none")
        ]

        for pattern in sorted(patterns):
            mask = (metadata["fraud_pattern"].astype(str) == pattern).to_numpy()
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            # In this pattern subset
            tp = int(np.sum((y_true[mask] == 1) & (y_pred[mask] == 1)))
            fn = int(np.sum((y_true[mask] == 1) & (y_pred[mask] == 0)))
            rec = float(tp / n_samples) if n_samples > 0 else 0.0

            # Overall precision for alerts triggered on this pattern
            pattern_alerts = int(np.sum(y_pred[mask] == 1))
            prec = float(tp / pattern_alerts) if pattern_alerts > 0 else 0.0

            results.append(PatternEvaluationResult(
                pattern_name=pattern,
                sample_count=n_samples,
                true_positives=tp,
                false_negatives=fn,
                recall=round(rec, 4),
                precision=round(prec, 4),
                is_low_support=n_samples < 5,
            ))

        return results

    def compare_drift(
        self,
        model_name: str,
        test_report: ModelMetricsReport,
        drift_report: ModelMetricsReport,
        test_patterns: list[PatternEvaluationResult],
        drift_patterns: list[PatternEvaluationResult],
    ) -> DriftComparisonResult:
        """Compute performance deltas between TEST and DRIFT_TEST."""
        pr_delta = round(drift_report.pr_auc - test_report.pr_auc, 4)
        rec_delta = round(drift_report.recall - test_report.recall, 4)
        f1_delta = round(drift_report.f1 - test_report.f1, 4)

        t_map = {p.pattern_name: p.recall for p in test_patterns}
        d_map = {p.pattern_name: p.recall for p in drift_patterns}

        pat_deltas = {}
        for pat in set(t_map.keys()) | set(d_map.keys()):
            r_test = t_map.get(pat, 0.0)
            r_drift = d_map.get(pat, 0.0)
            pat_deltas[pat] = round(r_drift - r_test, 4)

        return DriftComparisonResult(
            model_name=model_name,
            test_pr_auc=test_report.pr_auc,
            drift_pr_auc=drift_report.pr_auc,
            pr_auc_delta=pr_delta,
            test_recall=test_report.recall,
            drift_recall=drift_report.recall,
            recall_delta=rec_delta,
            test_f1=test_report.f1,
            drift_f1=drift_report.f1,
            f1_delta=f1_delta,
            pattern_drift_deltas=pat_deltas,
        )
