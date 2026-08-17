"""Point-in-time dataset loader for Phase 2 data files.

Loads relational tables (sql/*.csv), graph structure (graph/*.csv),
and auxiliary event/timeline files (auxiliary/*.csv), parsing timestamps
and providing a consistent container for feature computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class Phase2DataContainer:
    """In-memory representation of a loaded Phase 2 dataset."""
    dataset_name: str
    customers: pd.DataFrame
    accounts: pd.DataFrame
    devices: pd.DataFrame
    payment_tokens: pd.DataFrame
    addresses: pd.DataFrame
    merchants: pd.DataFrame
    sellers: pd.DataFrame
    sessions: pd.DataFrame
    transactions: pd.DataFrame
    labels: pd.DataFrame
    account_devices: pd.DataFrame
    account_payment_tokens: pd.DataFrame
    account_addresses: pd.DataFrame
    nodes: Optional[pd.DataFrame] = None
    relationships: Optional[pd.DataFrame] = None
    events: Optional[pd.DataFrame] = None
    splits: Optional[pd.DataFrame] = None
    ground_truth: Optional[pd.DataFrame] = None
    products: Optional[pd.DataFrame] = None


class Phase2DataLoader:
    """Loads and standardizes Phase 2 CSV files."""

    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path)
        self.sql_dir = self.dataset_path / "sql"
        self.graph_dir = self.dataset_path / "graph"
        self.aux_dir = self.dataset_path / "auxiliary"

    def load(self) -> Phase2DataContainer:
        """Load all available dataset files into standard DataFrames."""
        if not self.sql_dir.exists():
            raise FileNotFoundError(f"Missing SQL dataset directory: {self.sql_dir}")

        # 1. SQL Tables
        customers = pd.read_csv(self.sql_dir / "customers.csv")
        customers["created_at"] = pd.to_datetime(customers["created_at"], format="ISO8601", utc=True)

        accounts = pd.read_csv(self.sql_dir / "accounts.csv")
        accounts["created_at"] = pd.to_datetime(accounts["created_at"], format="ISO8601", utc=True)

        devices = pd.read_csv(self.sql_dir / "devices.csv")
        devices["first_seen_at"] = pd.to_datetime(devices["first_seen_at"], format="ISO8601", utc=True)

        payment_tokens = pd.read_csv(self.sql_dir / "payment_tokens.csv")
        payment_tokens["created_at"] = pd.to_datetime(payment_tokens["created_at"], format="ISO8601", utc=True)

        addresses = pd.read_csv(self.sql_dir / "addresses.csv")
        merchants = pd.read_csv(self.sql_dir / "merchants.csv")

        sellers = pd.read_csv(self.sql_dir / "sellers.csv")
        sellers["created_at"] = pd.to_datetime(sellers["created_at"], format="ISO8601", utc=True)

        sessions = pd.read_csv(self.sql_dir / "sessions.csv")
        sessions["started_at"] = pd.to_datetime(sessions["started_at"], format="ISO8601", utc=True)
        if "ended_at" in sessions.columns:
            sessions["ended_at"] = pd.to_datetime(sessions["ended_at"], format="ISO8601", utc=True)

        transactions = pd.read_csv(self.sql_dir / "transactions.csv")
        transactions["timestamp"] = pd.to_datetime(transactions["timestamp"], format="ISO8601", utc=True)

        labels = pd.read_csv(self.sql_dir / "labels.csv")

        account_devices = pd.read_csv(self.sql_dir / "account_devices.csv")
        account_devices["first_used_at"] = pd.to_datetime(account_devices["first_used_at"], format="ISO8601", utc=True)
        account_devices["last_used_at"] = pd.to_datetime(account_devices["last_used_at"], format="ISO8601", utc=True)

        account_payment_tokens = pd.read_csv(self.sql_dir / "account_payment_tokens.csv")
        account_payment_tokens["first_used_at"] = pd.to_datetime(account_payment_tokens["first_used_at"], format="ISO8601", utc=True)

        account_addresses = pd.read_csv(self.sql_dir / "account_addresses.csv")

        # 2. Graph Tables (if present)
        nodes = None
        if (self.graph_dir / "nodes.csv").exists():
            nodes = pd.read_csv(self.graph_dir / "nodes.csv")

        relationships = None
        if (self.graph_dir / "relationships.csv").exists():
            relationships = pd.read_csv(self.graph_dir / "relationships.csv")
            relationships["first_seen"] = pd.to_datetime(relationships["first_seen"], format="ISO8601", utc=True)
            relationships["last_seen"] = pd.to_datetime(relationships["last_seen"], format="ISO8601", utc=True)

        # 3. Auxiliary Tables (if present)
        events = None
        if (self.aux_dir / "events.csv").exists():
            events = pd.read_csv(self.aux_dir / "events.csv")
            events["timestamp"] = pd.to_datetime(events["timestamp"], format="ISO8601", utc=True)

        splits = None
        if (self.aux_dir / "splits.csv").exists():
            splits = pd.read_csv(self.aux_dir / "splits.csv")
            splits["timestamp"] = pd.to_datetime(splits["timestamp"], format="ISO8601", utc=True)

        ground_truth = None
        if (self.aux_dir / "ground_truth.csv").exists():
            ground_truth = pd.read_csv(self.aux_dir / "ground_truth.csv")

        products = None
        if (self.aux_dir / "products.csv").exists():
            products = pd.read_csv(self.aux_dir / "products.csv")

        # Ensure transactions and events are strictly sorted by timestamp (row-order invariance)
        transactions = transactions.sort_values("timestamp").reset_index(drop=True)
        if events is not None:
            events = events.sort_values("timestamp").reset_index(drop=True)
        if sessions is not None:
            sessions = sessions.sort_values("started_at").reset_index(drop=True)

        return Phase2DataContainer(
            dataset_name=self.dataset_path.name,
            customers=customers,
            accounts=accounts,
            devices=devices,
            payment_tokens=payment_tokens,
            addresses=addresses,
            merchants=merchants,
            sellers=sellers,
            sessions=sessions,
            transactions=transactions,
            labels=labels,
            account_devices=account_devices,
            account_payment_tokens=account_payment_tokens,
            account_addresses=account_addresses,
            nodes=nodes,
            relationships=relationships,
            events=events,
            splits=splits,
            ground_truth=ground_truth,
            products=products,
        )
