"""Unit tests for online/offline feature parity."""

import pytest
from src.serving.cache import AccountPointInTimeState
from src.serving.online_features import OnlineFeatureExtractor
from src.serving.schemas import TransactionPayload
from datetime import datetime, timezone


def test_online_feature_structural_parity():
    """Verify online feature extractor produces exact expected columns and dimensions."""
    expected_cols = ["amount", "log_amount", "amount_zscore", "sin_hour", "cos_hour", "velocity_1h"]
    extractor = OnlineFeatureExtractor(expected_cols)

    tx = TransactionPayload(
        transaction_id="TXN-P1",
        account_id="ACC-P1",
        amount=100.0,
        timestamp="2025-01-01T12:00:00Z",
    )
    acc_state = AccountPointInTimeState(
        account_id="ACC-P1",
        as_of=datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        total_past_transactions=5,
        velocity_10m=1,
        velocity_1h=2,
        velocity_24h=4,
        amount_sum_24h=350.0,
        time_since_prev_txn_seconds=120.0,
        distinct_devices_used=1,
        distinct_addresses_used=1,
        recent_failed_logins=0,
    )

    df_feats = extractor.extract_features(tx, acc_state)
    assert list(df_feats.columns) == expected_cols
    assert len(df_feats) == 1
    assert df_feats["amount"].iloc[0] == 100.0
    assert df_feats["velocity_1h"].iloc[0] == 2.0
