"""Statistical metrics, calibration error, and bootstrap significance engines."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.evaluation.config import CostModelConfig


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width binning."""
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob), 0.0, 1.0)
    bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        bin_lower = bin_limits[i]
        bin_upper = bin_limits[i + 1]
        in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper if i < n_bins - 1 else y_prob <= bin_upper)
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (bin_size / n) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_wilson_binomial_interval(
    k: int,
    n: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute Wilson score binomial confidence interval (center, lower, upper)."""
    if n == 0:
        return (0.0, 0.0, 0.0)

    z = 1.95996 if confidence == 0.95 else 2.576  # 95% vs 99%
    p_hat = k / n
    denom = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) / n) + ((z**2) / (4.0 * (n**2))))) / denom

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return (float(p_hat), float(lower), float(upper))


def compute_operational_cost(
    y_true: np.ndarray,
    decisions: List[str],
    cost_model: CostModelConfig | None = None,
) -> float:
    """Compute business decision cost."""
    cm = cost_model or CostModelConfig()
    y_true = np.asarray(y_true)
    total_cost = 0.0

    for yt, dec in zip(y_true, decisions):
        is_fraud = bool(yt == 1)
        if dec == "ALLOW":
            if is_fraud:
                total_cost += cm.cost_fn  # Missed fraud
        elif dec == "DECLINE":
            if not is_fraud:
                total_cost += cm.cost_fp  # Insulted customer
        elif dec == "STEP_UP_2FA":
            total_cost += cm.cost_stepup
            if is_fraud:
                pass  # Successfully challenged
        elif dec == "MANUAL_REVIEW":
            total_cost += cm.cost_review
            if not is_fraud:
                total_cost += 5.0  # Slight user delay friction

    return float(total_cost)


def paired_bootstrap_difference_ci(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired stratified bootstrap confidence intervals for Metric(A), Metric(B), and Delta."""
    rng = np.random.RandomState(random_seed)
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)
    n = len(y_true)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    vals_a = []
    vals_b = []
    deltas = []

    for _ in range(n_resamples):
        sample_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sample_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        sample_idx = np.concatenate([sample_pos, sample_neg])

        y_samp = y_true[sample_idx]
        sa_samp = scores_a[sample_idx]
        sb_samp = scores_b[sample_idx]

        ma = metric_fn(y_samp, sa_samp)
        mb = metric_fn(y_samp, sb_samp)

        vals_a.append(ma)
        vals_b.append(mb)
        deltas.append(mb - ma)

    alpha = (1.0 - confidence_level) / 2.0
    low_pct = alpha * 100.0
    high_pct = (1.0 - alpha) * 100.0

    return {
        "metric_a_mean": float(np.mean(vals_a)),
        "metric_a_ci": [float(np.percentile(vals_a, low_pct)), float(np.percentile(vals_a, high_pct))],
        "metric_b_mean": float(np.mean(vals_b)),
        "metric_b_ci": [float(np.percentile(vals_b, low_pct)), float(np.percentile(vals_b, high_pct))],
        "delta_mean": float(np.mean(deltas)),
        "delta_ci": [float(np.percentile(deltas, low_pct)), float(np.percentile(deltas, high_pct))],
        "p_value_two_tailed": float(np.mean(np.array(deltas) <= 0.0) if np.mean(deltas) > 0 else np.mean(np.array(deltas) >= 0.0)) * 2.0,
    }
