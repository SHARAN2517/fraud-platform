"""Thread-safe point-in-time state cache and idempotency engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.graph.temporal_graph import _parse_ts


@dataclass
class CachedEvent:
    """Historical event stored in point-in-time chronological cache."""
    event_id: str
    event_type: str
    timestamp: datetime
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AccountPointInTimeState:
    """Point-in-time account state computed strictly as_of timestamp."""
    account_id: str
    as_of: datetime
    total_past_transactions: int
    velocity_10m: int
    velocity_1h: int
    velocity_24h: int
    amount_sum_24h: float
    time_since_prev_txn_seconds: float
    distinct_devices_used: int
    distinct_addresses_used: int
    recent_failed_logins: int


class PointInTimeStateCache:
    """In-memory Redis-compatible sliding-window cache with point-in-time temporal boundaries."""

    def __init__(self, idempotency_ttl_seconds: int = 3600) -> None:
        self.lock = threading.RLock()
        self.idempotency_ttl = idempotency_ttl_seconds

        # Entity State Stores (Chronologically sorted lists)
        self.account_txns: Dict[str, List[Tuple[datetime, float, str, str]]] = defaultdict(list)  # (ts, amount, device_id, address_id)
        self.account_events: Dict[str, List[CachedEvent]] = defaultdict(list)
        self.device_accounts: Dict[str, List[Tuple[datetime, str]]] = defaultdict(list)  # (ts, account_id)
        self.address_accounts: Dict[str, List[Tuple[datetime, str]]] = defaultdict(list) # (ts, account_id)

        # Idempotency Cache: (idempotency_key -> (timestamp, cached_response_dict))
        self.idempotency_store: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def preload_from_dataset(self, dataset_path: str) -> None:
        """Preload initial historical state from SQL dataset."""
        from pathlib import Path
        ds = Path(dataset_path)
        txns_file = ds / "sql" / "transactions.csv"
        events_file = ds / "sql" / "events.csv"

        with self.lock:
            if txns_file.exists():
                df_tx = pd.read_csv(txns_file)
                for _, row in df_tx.iterrows():
                    ts = _parse_ts(row["timestamp"])
                    acc_id = str(row["account_id"])
                    amt = float(row.get("amount", 0.0))
                    dev_id = str(row.get("device_id", ""))
                    addr_id = str(row.get("shipping_address_id", ""))
                    self.account_txns[acc_id].append((ts, amt, dev_id, addr_id))
                    if dev_id:
                        self.device_accounts[dev_id].append((ts, acc_id))
                    if addr_id:
                        self.address_accounts[addr_id].append((ts, acc_id))

            if events_file.exists():
                df_ev = pd.read_csv(events_file)
                for _, row in df_ev.iterrows():
                    ts = _parse_ts(row["timestamp"])
                    acc_id = str(row["account_id"])
                    ev = CachedEvent(
                        event_id=str(row.get("event_id", "")),
                        event_type=str(row.get("event_type", "UNKNOWN")),
                        timestamp=ts,
                        properties={},
                    )
                    self.account_events[acc_id].append(ev)

            # Sort chronological lists
            for acc in self.account_txns:
                self.account_txns[acc].sort(key=lambda x: x[0])
            for acc in self.account_events:
                self.account_events[acc].sort(key=lambda x: x.timestamp)
            for dev in self.device_accounts:
                self.device_accounts[dev].sort(key=lambda x: x[0])
            for addr in self.address_accounts:
                self.address_accounts[addr].sort(key=lambda x: x[0])

    def get_account_state(
        self,
        account_id: str,
        as_of: datetime | str,
    ) -> AccountPointInTimeState:
        """Query account state strictly as of timestamp (all history > as_of ignored)."""
        ts = _parse_ts(as_of)

        with self.lock:
            past_txns = [x for x in self.account_txns.get(account_id, []) if x[0] <= ts]
            past_events = [x for x in self.account_events.get(account_id, []) if x.timestamp <= ts]

        total_tx = len(past_txns)
        vel_10m = sum(1 for x in past_txns if (ts - x[0]).total_seconds() <= 600)
        vel_1h = sum(1 for x in past_txns if (ts - x[0]).total_seconds() <= 3600)
        vel_24h = sum(1 for x in past_txns if (ts - x[0]).total_seconds() <= 86400)
        amt_24h = sum(x[1] for x in past_txns if (ts - x[0]).total_seconds() <= 86400)

        # Time since prev txn
        time_since_prev = -1.0
        if len(past_txns) >= 2:
            time_since_prev = max(0.0, (past_txns[-1][0] - past_txns[-2][0]).total_seconds())
        elif len(past_txns) == 1:
            time_since_prev = 86400.0  # Default 24h for first transaction

        distinct_devs = len(set(x[2] for x in past_txns if x[2]))
        distinct_addrs = len(set(x[3] for x in past_txns if x[3]))
        failed_logins = sum(1 for x in past_events if x.event_type == "LOGIN_FAILED" and (ts - x.timestamp).total_seconds() <= 3600)

        return AccountPointInTimeState(
            account_id=account_id,
            as_of=ts,
            total_past_transactions=total_tx,
            velocity_10m=vel_10m,
            velocity_1h=vel_1h,
            velocity_24h=vel_24h,
            amount_sum_24h=round(amt_24h, 2),
            time_since_prev_txn_seconds=round(time_since_prev, 2),
            distinct_devices_used=distinct_devs,
            distinct_addresses_used=distinct_addrs,
            recent_failed_logins=failed_logins,
        )

    def record_transaction(
        self,
        account_id: str,
        amount: float,
        timestamp: datetime | str,
        device_id: str = "",
        address_id: str = "",
    ) -> None:
        """Atomically append processed transaction into state stores."""
        ts = _parse_ts(timestamp)
        with self.lock:
            self.account_txns[account_id].append((ts, amount, device_id, address_id))
            self.account_txns[account_id].sort(key=lambda x: x[0])
            if device_id:
                self.device_accounts[device_id].append((ts, account_id))
                self.device_accounts[device_id].sort(key=lambda x: x[0])
            if address_id:
                self.address_accounts[address_id].append((ts, account_id))
                self.address_accounts[address_id].sort(key=lambda x: x[0])

    def check_idempotency(self, idempotency_key: str | None) -> Optional[Dict[str, Any]]:
        """Retrieve cached response if idempotency key exists and is unexpired."""
        if not idempotency_key:
            return None

        now = time.time()
        with self.lock:
            if idempotency_key in self.idempotency_store:
                cached_time, resp = self.idempotency_store[idempotency_key]
                if now - cached_time < self.idempotency_ttl:
                    return resp
                else:
                    del self.idempotency_store[idempotency_key]
        return None

    def store_idempotency(self, idempotency_key: str | None, response_dict: Dict[str, Any]) -> None:
        """Store response dict with timestamp."""
        if not idempotency_key:
            return
        now = time.time()
        with self.lock:
            self.idempotency_store[idempotency_key] = (now, response_dict)
