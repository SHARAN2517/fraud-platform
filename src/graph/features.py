"""Graph topological feature extractor and feature store."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.graph.config import GraphFeatureConfig
from src.graph.temporal_graph import TemporalEdge, TemporalGraph, _parse_ts


@dataclass
class GraphFeatureVector:
    """Calculated topological graph feature vector for a transaction."""
    transaction_id: str
    # Degree metrics
    graph_account_total_degree: int
    graph_account_device_degree: int
    graph_account_address_degree: int
    graph_account_token_degree: int
    graph_device_account_degree: int
    graph_address_account_degree: int
    graph_token_account_degree: int
    # Shared entity & cluster metrics
    graph_max_shared_device_accounts: int
    graph_max_shared_address_accounts: int
    graph_max_shared_token_accounts: int
    graph_total_shared_entity_peers: int
    graph_is_shared_device_cluster: int
    graph_is_shared_address_cluster: int
    graph_is_shared_token_cluster: int
    # Ego network metrics
    graph_ego_node_count_2hop: int
    graph_ego_edge_count_2hop: int
    graph_ego_density_2hop: float
    # Common neighbors & Jaccard
    graph_max_peer_jaccard: float
    graph_avg_peer_jaccard: float
    # Edge velocity
    graph_edges_created_last_1h: int
    graph_edges_created_last_24h: int
    graph_edges_created_last_7d: int
    # Centrality approximation
    graph_account_pagerank: float

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


class GraphFeatureExtractor:
    """Extracts point-in-time topological and graph-based features for transactions."""

    def __init__(
        self,
        graph: TemporalGraph,
        config: GraphFeatureConfig | None = None,
    ) -> None:
        self.graph = graph
        self.config = config or GraphFeatureConfig()
        self.feature_names = [
            "graph_account_total_degree",
            "graph_account_device_degree",
            "graph_account_address_degree",
            "graph_account_token_degree",
            "graph_device_account_degree",
            "graph_address_account_degree",
            "graph_token_account_degree",
            "graph_max_shared_device_accounts",
            "graph_max_shared_address_accounts",
            "graph_max_shared_token_accounts",
            "graph_total_shared_entity_peers",
            "graph_is_shared_device_cluster",
            "graph_is_shared_address_cluster",
            "graph_is_shared_token_cluster",
            "graph_ego_node_count_2hop",
            "graph_ego_edge_count_2hop",
            "graph_ego_density_2hop",
            "graph_max_peer_jaccard",
            "graph_avg_peer_jaccard",
            "graph_edges_created_last_1h",
            "graph_edges_created_last_24h",
            "graph_edges_created_last_7d",
            "graph_account_pagerank",
        ]

    def extract_features_for_transaction(
        self,
        transaction_id: str,
        account_id: str,
        timestamp: datetime | str,
        device_id: str | None = None,
        address_id: str | None = None,
        token_id: str | None = None,
    ) -> GraphFeatureVector:
        """Extract topological metrics at point-in-time <= timestamp."""
        ts = _parse_ts(timestamp)

        # 1. Degree metrics
        acc_neighbors = self.graph.get_neighbors_at(account_id, timestamp=ts)
        acc_total_deg = len(acc_neighbors)
        acc_dev_deg = len([n for n in acc_neighbors if n[1] == "Device"])
        acc_addr_deg = len([n for n in acc_neighbors if n[1] == "Address"])
        acc_tok_deg = len([n for n in acc_neighbors if n[1] == "PaymentToken"])

        dev_acc_deg = 0
        if device_id:
            dev_neighbors = self.graph.get_neighbors_at(device_id, timestamp=ts, target_types={"Account"})
            dev_acc_deg = len(dev_neighbors)

        addr_acc_deg = 0
        if address_id:
            addr_neighbors = self.graph.get_neighbors_at(address_id, timestamp=ts, target_types={"Account"})
            addr_acc_deg = len(addr_neighbors)

        tok_acc_deg = 0
        if token_id:
            tok_neighbors = self.graph.get_neighbors_at(token_id, timestamp=ts, target_types={"Account"})
            tok_acc_deg = len(tok_neighbors)

        # 2. Shared infrastructure & bipartite co-occurrences
        shared_devs = self.graph.get_shared_infrastructure_accounts(account_id, timestamp=ts, intermediate_types={"Device"})
        shared_addrs = self.graph.get_shared_infrastructure_accounts(account_id, timestamp=ts, intermediate_types={"Address"})
        shared_toks = self.graph.get_shared_infrastructure_accounts(account_id, timestamp=ts, intermediate_types={"PaymentToken"})

        max_shared_dev = max([len(accs) for accs in shared_devs.values()], default=0)
        max_shared_addr = max([len(accs) for accs in shared_addrs.values()], default=0)
        max_shared_tok = max([len(accs) for accs in shared_toks.values()], default=0)

        all_peer_accounts: Set[str] = set()
        for accs in shared_devs.values():
            all_peer_accounts.update(accs)
        for accs in shared_addrs.values():
            all_peer_accounts.update(accs)
        for accs in shared_toks.values():
            all_peer_accounts.update(accs)
        total_shared_peers = len(all_peer_accounts)

        is_dev_cluster = int(dev_acc_deg >= self.config.shared_cluster_min_size or max_shared_dev >= (self.config.shared_cluster_min_size - 1))
        is_addr_cluster = int(addr_acc_deg >= self.config.shared_cluster_min_size or max_shared_addr >= (self.config.shared_cluster_min_size - 1))
        is_tok_cluster = int(tok_acc_deg >= 2 or max_shared_tok >= 1)

        # 3. Ego-network metrics (2-hop)
        ego_nodes, ego_edges = self.graph.get_ego_network_at(account_id, timestamp=ts, max_hops=2)
        n_nodes = len(ego_nodes)
        n_edges = len(ego_edges)
        possible_edges = n_nodes * (n_nodes - 1) if n_nodes > 1 else 1
        ego_density = round(float(n_edges / possible_edges), 4) if n_nodes > 1 else 0.0

        # 4. Common neighbors & Jaccard similarity across intermediate entities
        jaccard_scores: List[float] = []
        acc_intermediates = {n[0] for n in acc_neighbors if n[1] in ("Device", "Address", "PaymentToken")}
        for peer_acc in all_peer_accounts:
            peer_neighbors = self.graph.get_neighbors_at(peer_acc, timestamp=ts)
            peer_intermediates = {n[0] for n in peer_neighbors if n[1] in ("Device", "Address", "PaymentToken")}
            intersection = len(acc_intermediates & peer_intermediates)
            union = len(acc_intermediates | peer_intermediates)
            if union > 0:
                jaccard_scores.append(intersection / union)

        max_jaccard = round(max(jaccard_scores, default=0.0), 4)
        avg_jaccard = round(float(np.mean(jaccard_scores)) if jaccard_scores else 0.0, 4)

        # 5. Temporal edge velocity in local ego-network
        t_1h = ts - timedelta(hours=1)
        t_24h = ts - timedelta(hours=24)
        t_7d = ts - timedelta(days=7)

        v_1h = sum(1 for e in ego_edges if e.first_seen >= t_1h)
        v_24h = sum(1 for e in ego_edges if e.first_seen >= t_24h)
        v_7d = sum(1 for e in ego_edges if e.first_seen >= t_7d)

        # 6. Fast point-in-time PageRank approximation
        # Based on local ego network degree centrality normalized by total active nodes
        pagerank_approx = round(float(acc_total_deg / (n_nodes + 1.0)), 5)

        return GraphFeatureVector(
            transaction_id=transaction_id,
            graph_account_total_degree=acc_total_deg,
            graph_account_device_degree=acc_dev_deg,
            graph_account_address_degree=acc_addr_deg,
            graph_account_token_degree=acc_tok_deg,
            graph_device_account_degree=dev_acc_deg,
            graph_address_account_degree=addr_acc_deg,
            graph_token_account_degree=tok_acc_deg,
            graph_max_shared_device_accounts=max_shared_dev,
            graph_max_shared_address_accounts=max_shared_addr,
            graph_max_shared_token_accounts=max_shared_tok,
            graph_total_shared_entity_peers=total_shared_peers,
            graph_is_shared_device_cluster=is_dev_cluster,
            graph_is_shared_address_cluster=is_addr_cluster,
            graph_is_shared_token_cluster=is_tok_cluster,
            graph_ego_node_count_2hop=n_nodes,
            graph_ego_edge_count_2hop=n_edges,
            graph_ego_density_2hop=ego_density,
            graph_max_peer_jaccard=max_jaccard,
            graph_avg_peer_jaccard=avg_jaccard,
            graph_edges_created_last_1h=v_1h,
            graph_edges_created_last_24h=v_24h,
            graph_edges_created_last_7d=v_7d,
            graph_account_pagerank=pagerank_approx,
        )

    def extract_features_for_split(
        self,
        dataset_path: str | Path,
        split_name: str,
    ) -> pd.DataFrame:
        """Extract graph feature matrix for a specific dataset split."""
        path = Path(dataset_path)
        txns_df = pd.read_csv(path / "sql" / "transactions.csv")
        splits_df = pd.read_csv(path / "auxiliary" / "splits.csv")

        # Join split partition cleanly
        split_col = "split_name" if "split_name" in splits_df.columns else "split"
        merged = txns_df.merge(splits_df[["transaction_id", split_col]], on="transaction_id")
        split_txns = merged[merged[split_col] == split_name].sort_values("timestamp")

        feature_records: List[Dict[str, Any]] = []
        for row in split_txns.itertuples():
            txn_id = str(row.transaction_id)
            acc_id = str(row.account_id)
            ts = str(row.timestamp)
            dev_id = str(row.device_id) if pd.notna(getattr(row, "device_id", None)) else None
            addr_id = str(row.shipping_address_id) if pd.notna(getattr(row, "shipping_address_id", None)) else None
            tok_id = str(row.payment_token_id) if pd.notna(getattr(row, "payment_token_id", None)) else None

            feat_vec = self.extract_features_for_transaction(
                transaction_id=txn_id,
                account_id=acc_id,
                timestamp=ts,
                device_id=dev_id,
                address_id=addr_id,
                token_id=tok_id,
            )
            feature_records.append(feat_vec.to_dict())

        return pd.DataFrame(feature_records)
