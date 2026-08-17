"""Community detection and entity cluster intelligence engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.graph.config import CommunityConfig
from src.graph.temporal_graph import TemporalGraph, _parse_ts


@dataclass
class AccountCommunityMetrics:
    """Community-level structural and behavioral metrics for an account."""
    community_size: int
    community_device_entropy: float
    community_address_entropy: float
    community_new_account_ratio: float
    community_emulator_count: int
    community_freight_forwarder_count: int
    is_multi_account_community: int

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


class CommunityDetector:
    """Detects point-in-time connected components and calculates cluster risk metrics."""

    def __init__(
        self,
        graph: TemporalGraph,
        config: CommunityConfig | None = None,
    ) -> None:
        self.graph = graph
        self.config = config or CommunityConfig()

    def get_account_community_at(
        self,
        account_id: str,
        timestamp: datetime | str,
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        """Extract connected accounts, devices, and addresses in the account's cluster at <= timestamp."""
        ts = _parse_ts(timestamp)
        visited_accounts: Set[str] = {account_id}
        frontier_accounts: Set[str] = {account_id}
        cluster_devices: Set[str] = set()
        cluster_addresses: Set[str] = set()

        while frontier_accounts:
            next_frontier: Set[str] = set()
            for acc in frontier_accounts:
                # Find devices & addresses linked to this account at <= ts
                neighbors = self.graph.get_neighbors_at(
                    acc, timestamp=ts, target_types={"Device", "Address"}
                )
                for entity_id, entity_type, _ in neighbors:
                    if entity_type == "Device":
                        cluster_devices.add(entity_id)
                    elif entity_type == "Address":
                        cluster_addresses.add(entity_id)

                    # Find other accounts linked to this entity at <= ts
                    peer_accs = self.graph.get_neighbors_at(
                        entity_id, timestamp=ts, target_types={"Account"}
                    )
                    for peer_id, _, _ in peer_accs:
                        if peer_id not in visited_accounts:
                            visited_accounts.add(peer_id)
                            next_frontier.add(peer_id)

            frontier_accounts = next_frontier
            if len(visited_accounts) >= self.config.max_community_size:
                break

        return visited_accounts, cluster_devices, cluster_addresses

    def compute_community_metrics(
        self,
        account_id: str,
        timestamp: datetime | str,
    ) -> AccountCommunityMetrics:
        """Compute point-in-time community metrics for an account."""
        ts = _parse_ts(timestamp)
        community_accs, community_devs, community_addrs = self.get_account_community_at(
            account_id, timestamp=ts
        )

        n_accs = len(community_accs)
        is_multi = int(n_accs >= self.config.min_community_size)

        # 1. Device entropy across community accounts
        dev_counts: Dict[str, int] = defaultdict(int)
        emulator_count = 0
        for dev_id in community_devs:
            dev_node = self.graph.nodes.get(dev_id)
            if dev_node and dev_node.properties.get("is_emulator_flag", False):
                emulator_count += 1
            # Count accounts per device
            dev_acc_count = len(self.graph.get_neighbors_at(dev_id, timestamp=ts, target_types={"Account"}))
            dev_counts[dev_id] = dev_acc_count

        total_dev_links = sum(dev_counts.values())
        dev_entropy = 0.0
        if total_dev_links > 0:
            for c in dev_counts.values():
                p = c / total_dev_links
                if p > 0:
                    dev_entropy -= p * math.log2(p)

        # 2. Address entropy & freight forwarders
        addr_counts: Dict[str, int] = defaultdict(int)
        ff_count = 0
        for addr_id in community_addrs:
            addr_node = self.graph.nodes.get(addr_id)
            if addr_node and addr_node.properties.get("is_freight_forwarder_flag", False):
                ff_count += 1
            addr_acc_count = len(self.graph.get_neighbors_at(addr_id, timestamp=ts, target_types={"Account"}))
            addr_counts[addr_id] = addr_acc_count

        total_addr_links = sum(addr_counts.values())
        addr_entropy = 0.0
        if total_addr_links > 0:
            for c in addr_counts.values():
                p = c / total_addr_links
                if p > 0:
                    addr_entropy -= p * math.log2(p)

        # 3. New account ratio in community (created within 7 days of timestamp)
        new_acc_count = 0
        seven_days_prior = ts - timedelta(days=7)
        for acc in community_accs:
            acc_node = self.graph.nodes.get(acc)
            if acc_node and acc_node.first_seen and acc_node.first_seen >= seven_days_prior:
                new_acc_count += 1

        new_ratio = round(float(new_acc_count / n_accs), 4) if n_accs > 0 else 0.0

        return AccountCommunityMetrics(
            community_size=n_accs,
            community_device_entropy=round(dev_entropy, 4),
            community_address_entropy=round(addr_entropy, 4),
            community_new_account_ratio=new_ratio,
            community_emulator_count=emulator_count,
            community_freight_forwarder_count=ff_count,
            is_multi_account_community=is_multi,
        )
