"""Comprehensive metrics evaluation framework for imbalanced fraud detection.

Calculates:
1. Ranking metrics (PR-AUC / Average Precision as primary, ROC-AUC as secondary).
2. Point-in-time classification metrics at operational thresholds (Precision, Recall, F1, Specificity, FPR, FNR, Confusion Matrix).
3. Analyst review capacity metrics (Precision@K, Recall@K for top K% highest risk alerts).
4. Business-oriented cost-sensitive evaluation across multiple cost scenarios.
5. Random baseline reference performance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ConfusionMatrixData:
    """Standardized confusion matrix representation."""
    tp: int
    fp: int
    tn: int
    fn: int
    total: int


@dataclass
class CapacityMetric:
    """Performance at a specific analyst review capacity threshold (e.g. Top 1%, Top 5%)."""
    capacity_ratio: float
    cutoff_rank: int
    precision: float
    recall: float
    fraud_captured: int
    total_fraud: int


@dataclass
class CostEvaluationResult:
    """Financial/operational cost breakdown under specific FP and FN unit costs."""
    scenario_name: str
    fp_cost: float
    fn_cost: float
    total_cost: float
    cost_per_transaction: float


@dataclass
class ModelMetricsReport:
    """Comprehensive performance metrics report for a model on a given dataset split."""
    split_name: str
    total_samples: int
    fraud_samples: int
    legitimate_samples: int
    fraud_prevalence: float
    
    # Ranking metrics (Threshold-independent)
    pr_auc: float
    roc_auc: float
    random_baseline_pr_auc: float

    # Classification metrics at operating threshold
    operating_threshold: float
    precision: float
    recall: float
    f1: float
    specificity: float
    fpr: float
    fnr: float
    confusion: ConfusionMatrixData

    # Capacity metrics
    capacity_metrics: list[CapacityMetric] = field(default_factory=list)

    # Cost metrics
    cost_evaluations: list[CostEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to serializable dictionary."""
        return asdict(self)


def calculate_precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k_ratio: float) -> CapacityMetric:
    """Calculate Precision@K and Recall@K where K is top k_ratio fraction of all transactions."""
    n_total = len(y_true)
    k_count = max(1, int(np.ceil(n_total * k_ratio)))
    total_fraud = int(np.sum(y_true))

    # Rank by score descending
    sorted_indices = np.argsort(-y_score)
    top_k_indices = sorted_indices[:k_count]
    top_k_labels = y_true[top_k_indices]

    fraud_captured = int(np.sum(top_k_labels))
    precision = float(fraud_captured / k_count)
    recall = float(fraud_captured / total_fraud) if total_fraud > 0 else 0.0

    return CapacityMetric(
        capacity_ratio=round(k_ratio, 4),
        cutoff_rank=k_count,
        precision=round(precision, 4),
        recall=round(recall, 4),
        fraud_captured=fraud_captured,
        total_fraud=total_fraud,
    )


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    split_name: str = "test",
    threshold: float = 0.5,
    capacities: list[float] | None = None,
    cost_scenarios: list[Any] | None = None,
) -> ModelMetricsReport:
    """Compute complete metric suite for predictions against ground-truth labels."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    total_samples = len(y_true)
    fraud_samples = int(np.sum(y_true))
    legit_samples = total_samples - fraud_samples
    prevalence = float(fraud_samples / total_samples) if total_samples > 0 else 0.0

    # 1. Ranking Metrics
    try:
        pr_auc_val = float(average_precision_score(y_true, y_score))
    except Exception:
        pr_auc_val = 0.0

    try:
        roc_auc_val = float(roc_auc_score(y_true, y_score))
    except Exception:
        roc_auc_val = 0.5

    # 2. Classification Metrics at threshold
    y_pred = (y_score >= threshold).astype(int)

    if total_samples > 0 and len(np.unique(y_true)) > 1:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    else:
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    conf = ConfusionMatrixData(tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn), total=total_samples)

    # 3. Capacity Metrics (Top 1%, 2%, 5%, 10%)
    cap_list = capacities or [0.01, 0.02, 0.05, 0.10]
    cap_results = [calculate_precision_at_k(y_true, y_score, k) for k in cap_list]

    # 4. Cost Scenarios
    cost_results: list[CostEvaluationResult] = []
    if cost_scenarios:
        for scenario in cost_scenarios:
            c_fp = getattr(scenario, "fp_cost", 1.0)
            c_fn = getattr(scenario, "fn_cost", 10.0)
            s_name = getattr(scenario, "name", "Cost_Scenario")
            total_c = float(fp * c_fp + fn * c_fn)
            per_tx_c = float(total_c / total_samples) if total_samples > 0 else 0.0
            cost_results.append(CostEvaluationResult(
                scenario_name=s_name,
                fp_cost=c_fp,
                fn_cost=c_fn,
                total_cost=round(total_c, 2),
                cost_per_transaction=round(per_tx_c, 4),
            ))

    return ModelMetricsReport(
        split_name=split_name,
        total_samples=total_samples,
        fraud_samples=fraud_samples,
        legitimate_samples=legit_samples,
        fraud_prevalence=round(prevalence, 4),
        pr_auc=round(pr_auc_val, 4),
        roc_auc=round(roc_auc_val, 4),
        random_baseline_pr_auc=round(prevalence, 4),
        operating_threshold=round(threshold, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        specificity=round(spec, 4),
        fpr=round(fpr, 4),
        fnr=round(fnr, 4),
        confusion=conf,
        capacity_metrics=cap_results,
        cost_evaluations=cost_results,
    )
