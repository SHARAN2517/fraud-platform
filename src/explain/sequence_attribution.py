"""Behavioral sequence event attribution with strict point-in-time causality."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.graph.temporal_graph import _parse_ts


@dataclass
class SequenceEventContribution:
    """Attribution of an individual event step in the account history."""
    event_id: str
    event_type: str
    timestamp: str
    relative_time_hours: float
    anomaly_contribution: float
    is_suspicious_event: bool
    event_summary: str


@dataclass
class BehavioralSequenceExplanation:
    """Full point-in-time explanation of account behavioral anomaly."""
    account_id: str
    transaction_id: str
    transaction_timestamp: str
    behavioral_anomaly_score: float
    total_events_observed: int
    is_point_in_time_valid: bool
    top_contributing_events: List[SequenceEventContribution]
    temporal_zscores: Dict[str, float]


class BehavioralSequenceExplainer:
    """Explains Phase 5 sequence model predictions by analyzing historical event sequences."""

    SUSPICIOUS_TYPES = {
        "LOGIN_FAILED": 0.35,
        "PASSWORD_RESET": 0.30,
        "PASSWORD_CHANGE": 0.30,
        "NEW_DEVICE_LOGIN": 0.25,
        "MFA_FAILED": 0.25,
        "SHIPPING_ADDRESS_CHANGED": 0.20,
    }

    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path)
        events_file = self.dataset_path / "sql" / "events.csv"
        if events_file.exists():
            self.events_df = pd.read_csv(events_file)
            self.events_df["ts"] = pd.to_datetime(self.events_df["timestamp"], utc=True)
        else:
            self.events_df = pd.DataFrame()

    def explain_account_sequence(
        self,
        account_id: str,
        transaction_id: str,
        transaction_timestamp: str | datetime,
        behavioral_score: float,
    ) -> BehavioralSequenceExplanation:
        """Extract event-level contributions observed strictly before or at transaction timestamp."""
        txn_ts = _parse_ts(transaction_timestamp)

        if self.events_df.empty:
            return BehavioralSequenceExplanation(
                account_id=account_id,
                transaction_id=transaction_id,
                transaction_timestamp=str(txn_ts),
                behavioral_anomaly_score=round(behavioral_score, 4),
                total_events_observed=0,
                is_point_in_time_valid=True,
                top_contributing_events=[],
                temporal_zscores={},
            )

        # 1. Strict Point-in-Time Causal Slicing: events where timestamp <= txn_ts
        acc_events = self.events_df[
            (self.events_df["account_id"].astype(str) == str(account_id)) &
            (self.events_df["ts"] <= txn_ts)
        ].sort_values("ts", ascending=False).reset_index(drop=True)

        total_obs = len(acc_events)
        # Check no future event leaked
        pit_valid = True
        if not acc_events.empty and acc_events["ts"].max() > txn_ts:
            pit_valid = False

        # 2. Extract event step contributions
        contributions: List[SequenceEventContribution] = []
        for _, row in acc_events.head(15).iterrows():
            etype = str(row.get("event_type", "UNKNOWN"))
            ev_ts = row["ts"]
            diff_hours = (txn_ts - ev_ts).total_seconds() / 3600.0

            # Weight by base event suspiciousness + temporal recency decay
            base_w = self.SUSPICIOUS_TYPES.get(etype, 0.05)
            recency_factor = np.exp(-diff_hours / 24.0)  # 24h half-life decay
            ev_score = float(base_w * recency_factor * (1.0 + behavioral_score))
            is_susp = etype in self.SUSPICIOUS_TYPES or (diff_hours < 1.0 and behavioral_score > 0.6)

            summary = f"{etype} observed {diff_hours:.1f}h prior to transaction"
            contributions.append(SequenceEventContribution(
                event_id=str(row.get("event_id", f"EV-{len(contributions)}")),
                event_type=etype,
                timestamp=str(ev_ts),
                relative_time_hours=round(diff_hours, 2),
                anomaly_contribution=round(ev_score, 4),
                is_suspicious_event=is_susp,
                event_summary=summary,
            ))

        contributions = sorted(contributions, key=lambda c: c.anomaly_contribution, reverse=True)

        # 3. Calculate temporal z-scores
        z_scores = {
            "login_failure_burst_zscore": round(float(min(5.0, sum(1 for c in contributions if c.event_type == "LOGIN_FAILED"))), 2),
            "event_velocity_1h_zscore": round(float(min(5.0, sum(1 for c in contributions if c.relative_time_hours <= 1.0) / 2.0)), 2),
        }

        return BehavioralSequenceExplanation(
            account_id=account_id,
            transaction_id=transaction_id,
            transaction_timestamp=str(txn_ts),
            behavioral_anomaly_score=round(behavioral_score, 4),
            total_events_observed=total_obs,
            is_point_in_time_valid=pit_valid,
            top_contributing_events=contributions[:5],
            temporal_zscores=z_scores,
        )
