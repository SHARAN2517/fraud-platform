"""Distributional drift quantification between TEST and DRIFT_TEST splits."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.models.dataset import DatasetLoader


def compute_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """Compute Population Stability Index (PSI) between two continuous distributions."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    percentiles = np.linspace(0, 100, num_buckets + 1)
    bucket_limits = np.percentile(expected, percentiles)
    bucket_limits[0] = -np.inf
    bucket_limits[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bucket_limits)
    act_counts, _ = np.histogram(actual, bins=bucket_limits)

    exp_pct = np.clip(exp_counts / len(expected), 1e-4, 1.0)
    act_pct = np.clip(act_counts / len(actual), 1e-4, 1.0)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def analyze_split_drift(dataset_path: str = "data/datasets/dev_1k") -> dict:
    """Analyze covariate shift, fraud prevalence shift, and KS tests between TEST and DRIFT_TEST."""
    loader = DatasetLoader(Path(dataset_path))
    data = loader.load_and_preprocess()

    df_test = data.test.X.copy()
    df_drift = data.drift_test.X.copy()

    y_test = data.test.y
    y_drift = data.drift_test.y

    drift_report = {
        "sample_sizes": {
            "test_n": len(y_test),
            "drift_test_n": len(y_drift),
        },
        "fraud_prevalence": {
            "test_fraud_rate": float(np.mean(y_test)),
            "test_fraud_count": int(np.sum(y_test)),
            "drift_fraud_rate": float(np.mean(y_drift)),
            "drift_fraud_count": int(np.sum(y_drift)),
        },
        "feature_drift": {},
    }

    key_features = ["amount", "log_amount", "amount_zscore", "sin_hour", "cos_hour", "velocity_1h", "account_age_days"]
    for feat in key_features:
        if feat in df_test.columns:
            vals_te = df_test[feat].to_numpy()
            vals_dr = df_drift[feat].to_numpy()
            ks_stat, ks_pval = ks_2samp(vals_te, vals_dr)
            psi = compute_psi(vals_te, vals_dr)
            drift_report["feature_drift"][feat] = {
                "psi": round(psi, 4),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_pval), 4),
                "test_mean": round(float(np.mean(vals_te)), 2),
                "drift_mean": round(float(np.mean(vals_dr)), 2),
                "is_drift_significant": bool(ks_pval < 0.05 or psi > 0.10),
            }

    return drift_report


if __name__ == "__main__":
    import json
    rep = analyze_split_drift()
    print(json.dumps(rep, indent=2))
