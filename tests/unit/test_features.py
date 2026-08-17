"""Unit tests for Phase 3 feature engineering extraction and families."""

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest

from src.features.config import FeatureConfig
from src.features.extractor import FeatureExtractor
from src.features.loader import Phase2DataLoader
from src.features.registry import FeatureRegistry


@pytest.fixture
def dev_container():
    """Load the dev_1k Phase 2 dataset container."""
    loader = Phase2DataLoader("data/datasets/dev_1k")
    return loader.load()


def test_feature_extractor_produces_all_registered_columns(dev_container):
    """Verify that every feature registered in FeatureRegistry is present in the output DataFrame."""
    reg = FeatureRegistry()
    extractor = FeatureExtractor(dev_container, registry=reg)
    df = extractor.extract_features()

    registered_names = set(reg.feature_names())
    df_cols = set(df.columns) - {"transaction_id", "account_id", "timestamp"}

    assert registered_names == df_cols
    assert len(df) == len(dev_container.transactions)


def test_transaction_features_values_and_log_transform(dev_container):
    """Verify amount and log_amount relationships."""
    extractor = FeatureExtractor(dev_container)
    df = extractor.extract_features()

    for idx, row in df.head(50).iterrows():
        amt = row["amount"]
        assert amt >= 0
        expected_log = np.log1p(amt)
        assert np.isclose(row["log_amount"], expected_log, atol=1e-5)


def test_account_history_monotonically_increases(dev_container):
    """Verify that account_lifetime_txns and lifetime_spend strictly increase with each transaction for an account."""
    extractor = FeatureExtractor(dev_container)
    df = extractor.extract_features()

    for acc_id, group in df.groupby("account_id"):
        if len(group) > 1:
            tx_counts = group["account_lifetime_txns"].tolist()
            # Prior transaction count must be 0, 1, 2, ...
            assert tx_counts == list(range(len(group)))

            spends = group["account_lifetime_spend"].tolist()
            for i in range(len(spends) - 1):
                assert spends[i] <= spends[i + 1]


def test_velocity_window_hierarchy(dev_container):
    """Verify nested window hierarchy: txns_last_1m <= txns_last_5m <= txns_last_15m <= txns_last_1h <= txns_last_6h <= txns_last_24h <= txns_last_7d."""
    extractor = FeatureExtractor(dev_container)
    df = extractor.extract_features()

    for _, row in df.iterrows():
        assert row["txns_last_1m"] <= row["txns_last_5m"]
        assert row["txns_last_5m"] <= row["txns_last_15m"]
        assert row["txns_last_15m"] <= row["txns_last_1h"]
        assert row["txns_last_1h"] <= row["txns_last_6h"]
        assert row["txns_last_6h"] <= row["txns_last_24h"]
        assert row["txns_last_24h"] <= row["txns_last_7d"]
        assert row["spend_last_1h"] <= row["spend_last_24h"]


def test_zero_history_null_semantics(dev_container):
    """Verify that transactions with 0 prior history yield null for mean, std, z-score and false for history flag."""
    extractor = FeatureExtractor(dev_container)
    df = extractor.extract_features()

    first_txns = df[df["account_lifetime_txns"] == 0]
    assert len(first_txns) > 0

    for _, row in first_txns.iterrows():
        assert row["has_account_transaction_history"] is False
        assert pd.isna(row["account_avg_amount_hist"])
        assert pd.isna(row["account_median_amount_hist"])
        assert pd.isna(row["account_amount_std_hist"])
        assert pd.isna(row["amount_to_account_mean_ratio"])
        assert pd.isna(row["amount_zscore_account"])
        assert pd.isna(row["time_since_prev_txn_seconds"])


def test_cyclical_temporal_encodings(dev_container):
    """Verify sin/cos cyclical temporal encodings are in [-1, 1] and satisfy sin^2 + cos^2 = 1."""
    extractor = FeatureExtractor(dev_container)
    df = extractor.extract_features()

    for _, row in df.head(100).iterrows():
        sin_h = row["sin_hour"]
        cos_h = row["cos_hour"]
        assert -1.0 <= sin_h <= 1.0
        assert -1.0 <= cos_h <= 1.0
        assert np.isclose(sin_h**2 + cos_h**2, 1.0, atol=1e-5)

        sin_d = row["sin_day_of_week"]
        cos_d = row["cos_day_of_week"]
        assert -1.0 <= sin_d <= 1.0
        assert -1.0 <= cos_d <= 1.0
        assert np.isclose(sin_d**2 + cos_d**2, 1.0, atol=1e-5)
