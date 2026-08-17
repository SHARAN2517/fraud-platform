"""Point-in-time historical behavioral baseline and interpretable deviation feature engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.models.behavioral.config import BehavioralBaselineConfig


@dataclass
class AccountHistoricalProfile:
    """Point-in-time statistical summary of an account's legitimate history strictly before T."""
    account_id: str
    txn_count: int = 0
    amounts: list[float] = field(default_factory=list)
    session_durations: list[float] = field(default_factory=list)
    product_views_per_session: list[int] = field(default_factory=list)
    active_hours_counts: list[int] = field(default_factory=lambda: [0] * 24)
    devices: set[str] = field(default_factory=set)
    networks: set[str] = field(default_factory=set)
    categories: set[str] = field(default_factory=set)
    last_txn_timestamp: Optional[pd.Timestamp] = None


class BehavioralBaselineEngine:
    """Builds historical baseline profiles and extracts interpretable deviation features."""

    def __init__(self, config: BehavioralBaselineConfig | None = None) -> None:
        self.config = config or BehavioralBaselineConfig()
        self.feature_names = [
            "amount_deviation_zscore",
            "amount_to_median_ratio",
            "active_hour_log_prob_deviation",
            "session_duration_deviation_zscore",
            "browsing_depth_ratio_to_hist",
            "inter_txn_hours_deviation",
            "device_is_novel",
            "composite_behavioral_deviation_score",
        ]

    def extract_deviations_for_split(
        self,
        dataset_path: str | Path,
        split_name: str,
    ) -> pd.DataFrame:
        """Calculate point-in-time behavioral baseline and deviations for each transaction in the split."""
        path = Path(dataset_path)
        events_df = pd.read_csv(path / "auxiliary" / "events.csv")
        txns_df = pd.read_csv(path / "sql" / "transactions.csv")
        splits_df = pd.read_csv(path / "auxiliary" / "splits.csv").set_index("transaction_id")

        events_df["ts"] = pd.to_datetime(events_df["timestamp"], format="ISO8601", utc=True)
        events_df = events_df.sort_values(by=["ts", "event_id"]).reset_index(drop=True)

        txns_df["ts"] = pd.to_datetime(txns_df["timestamp"], format="ISO8601", utc=True)
        txns_df = txns_df.sort_values(by=["ts", "transaction_id"]).reset_index(drop=True)

        # Split transactions
        target_tids = set(splits_df[splits_df["split_name"] == split_name].index)
        split_txns = txns_df[txns_df["transaction_id"].isin(target_tids)].copy()

        # Group all prior events and transactions by account
        events_by_account: dict[str, list[dict[str, Any]]] = {}
        for row in events_df.itertuples():
            acc = row.account_id
            if acc not in events_by_account:
                events_by_account[acc] = []
            events_by_account[acc].append({
                "event_id": row.event_id,
                "event_type": row.event_type,
                "timestamp": row.ts,
                "session_id": row.session_id,
                "device_id": getattr(row, "device_id", "unknown"),
            })

        txns_by_account: dict[str, list[dict[str, Any]]] = {}
        for row in txns_df.itertuples():
            acc = row.account_id
            if acc not in txns_by_account:
                txns_by_account[acc] = []
            txns_by_account[acc].append({
                "transaction_id": row.transaction_id,
                "amount": float(row.amount),
                "timestamp": row.ts,
                "device_id": getattr(row, "device_id", "unknown"),
            })

        deviation_rows = []
        for row in split_txns.itertuples():
            acc = row.account_id
            txn_ts = row.ts
            txn_amt = float(row.amount)
            txn_dev = getattr(row, "device_id", "unknown")

            # 1. Historical Transactions strictly before txn_ts
            prior_txns = [t for t in txns_by_account.get(acc, []) if t["timestamp"] < txn_ts]
            # 2. Historical Events strictly before txn_ts
            prior_events = [e for e in events_by_account.get(acc, []) if e["timestamp"] <= txn_ts]

            # Build Point-in-Time Profile
            amounts = [t["amount"] for t in prior_txns]
            known_devices = {e["device_id"] for e in prior_events if e["device_id"] != "unknown"}
            known_devices.update({t["device_id"] for t in prior_txns if t["device_id"] != "unknown"})

            # Active hours distribution from historical events
            hour_counts = [0] * 24
            for e in prior_events:
                hour_counts[e["timestamp"].hour] += 1
            tot_events = len(prior_events)

            # Amount Deviation
            if len(amounts) >= self.config.min_history_txns:
                mean_amt = float(np.mean(amounts))
                std_amt = float(np.std(amounts)) + self.config.epsilon
                med_amt = float(np.median(amounts)) + self.config.epsilon
                amt_zscore = float((txn_amt - mean_amt) / std_amt)
                amt_med_ratio = float(txn_amt / med_amt)
            else:
                amt_zscore = 0.0
                amt_med_ratio = 1.0

            # Active Hour Deviation (Negative Log Probability)
            curr_hour = txn_ts.hour
            if tot_events >= self.config.min_history_events:
                hour_prob = (hour_counts[curr_hour] + 1.0) / (tot_events + 24.0)  # Laplace smoothed
                hour_log_prob_dev = float(-np.log(hour_prob))
            else:
                hour_log_prob_dev = float(-np.log(1.0 / 24.0))

            # Current Session Browsing Dynamics up to txn_ts
            # Find events in same session as transaction
            curr_session_events = [e for e in prior_events if (txn_ts - e["timestamp"]).total_seconds() <= 3600]
            curr_views = sum(1 for e in curr_session_events if e["event_type"] == "product_view")
            
            # Historical average views per session
            if len(prior_events) >= self.config.min_history_events:
                # Estimate sessions
                sessions = set(e["session_id"] for e in prior_events)
                n_sess = max(1, len(sessions))
                tot_hist_views = sum(1 for e in prior_events if e["event_type"] == "product_view")
                mean_views = float(tot_hist_views / n_sess) + self.config.epsilon
                browsing_depth_ratio = float(curr_views / mean_views)
            else:
                browsing_depth_ratio = 1.0

            # Session duration deviation
            if curr_session_events:
                curr_duration = (txn_ts - curr_session_events[0]["timestamp"]).total_seconds()
            else:
                curr_duration = 0.0
            sess_dur_zscore = float(np.clip(curr_duration / 300.0, 0.0, 10.0))

            # Inter-Transaction time deviation
            if prior_txns:
                last_txn_ts = prior_txns[-1]["timestamp"]
                inter_hrs = float((txn_ts - last_txn_ts).total_seconds() / 3600.0)
                inter_hrs_dev = float(np.clip(1.0 / (inter_hrs + 0.1), 0.0, 10.0))
            else:
                inter_hrs_dev = 0.0

            # Device Novelty
            is_novel_dev = 1.0 if (known_devices and txn_dev not in known_devices and txn_dev != "unknown") else 0.0

            # Normalized Composite Behavioral Deviation Score in [0, 1]
            comp_score = float(
                0.25 * np.clip(abs(amt_zscore) / 3.0, 0.0, 1.0)
                + 0.20 * np.clip(hour_log_prob_dev / 5.0, 0.0, 1.0)
                + 0.20 * np.clip(inter_hrs_dev / 5.0, 0.0, 1.0)
                + 0.20 * is_novel_dev
                + 0.15 * (1.0 if browsing_depth_ratio < 0.2 else 0.0)
            )

            deviation_rows.append({
                "transaction_id": row.transaction_id,
                "amount_deviation_zscore": amt_zscore,
                "amount_to_median_ratio": amt_med_ratio,
                "active_hour_log_prob_deviation": hour_log_prob_dev,
                "session_duration_deviation_zscore": sess_dur_zscore,
                "browsing_depth_ratio_to_hist": browsing_depth_ratio,
                "inter_txn_hours_deviation": inter_hrs_dev,
                "device_is_novel": is_novel_dev,
                "composite_behavioral_deviation_score": comp_score,
            })

        df_dev = pd.DataFrame(deviation_rows).set_index("transaction_id")
        return df_dev[self.feature_names]
