"""Point-in-time temporal entity relationship graph engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.graph.config import TemporalGraphConfig


def _parse_ts(ts_val: Any) -> datetime:
    """Parse string or datetime to timezone-aware UTC datetime."""
    if isinstance(ts_val, datetime):
        return ts_val if ts_val.tzinfo is not None else ts_val.replace(tzinfo=timezone.utc)
    if isinstance(ts_val, str):
        # Handle ISO strings
        dt = datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    raise ValueError(f"Cannot parse timestamp: {ts_val}")


@dataclass
class TemporalEdge:
    """Directed edge with temporal lifecycle metadata."""
    source_id: str
    source_type: str
    relationship_type: str
    target_id: str
    target_type: str
    first_seen: datetime
    last_seen: datetime
    event_count: int = 1


@dataclass
class TemporalNode:
    """Graph entity node with properties and first-seen timestamp."""
    node_id: str
    node_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    first_seen: Optional[datetime] = None


class TemporalGraph:
    """Point-in-time temporal graph engine ensuring strict zero-lookahead semantics."""

    def __init__(self, config: TemporalGraphConfig | None = None) -> None:
        self.config = config or TemporalGraphConfig()
        self.nodes: Dict[str, TemporalNode] = {}
        # Outgoing adjacency: source_id -> list of TemporalEdge
        self.out_edges: Dict[str, List[TemporalEdge]] = defaultdict(list)
        # Incoming adjacency: target_id -> list of TemporalEdge
        self.in_edges: Dict[str, List[TemporalEdge]] = defaultdict(list)
        # All edges sorted by first_seen for efficient temporal filtering
        self.all_edges: List[TemporalEdge] = []

    def add_node(
        self,
        node_id: str,
        node_type: str,
        properties: Dict[str, Any] | None = None,
        first_seen: datetime | None = None,
    ) -> None:
        """Register or update an entity node in the graph."""
        props = properties or {}
        if first_seen is None and "created_at" in props:
            try:
                first_seen = _parse_ts(props["created_at"])
            except Exception:
                pass
        elif first_seen is None and "first_seen_at" in props:
            try:
                first_seen = _parse_ts(props["first_seen_at"])
            except Exception:
                pass

        if node_id not in self.nodes:
            self.nodes[node_id] = TemporalNode(
                node_id=node_id,
                node_type=node_type,
                properties=props,
                first_seen=first_seen,
            )
        else:
            self.nodes[node_id].properties.update(props)
            if first_seen and (self.nodes[node_id].first_seen is None or first_seen < self.nodes[node_id].first_seen):
                self.nodes[node_id].first_seen = first_seen

    def add_edge(
        self,
        source_id: str,
        source_type: str,
        relationship_type: str,
        target_id: str,
        target_type: str,
        first_seen: datetime | str,
        last_seen: datetime | str,
        event_count: int = 1,
    ) -> None:
        """Add a directed temporal relationship edge."""
        fs = _parse_ts(first_seen)
        ls = _parse_ts(last_seen)

        # Ensure endpoint nodes are registered
        if source_id not in self.nodes:
            self.add_node(source_id, source_type, first_seen=fs)
        if target_id not in self.nodes:
            self.add_node(target_id, target_type, first_seen=fs)

        edge = TemporalEdge(
            source_id=source_id,
            source_type=source_type,
            relationship_type=relationship_type,
            target_id=target_id,
            target_type=target_type,
            first_seen=fs,
            last_seen=ls,
            event_count=event_count,
        )

        self.out_edges[source_id].append(edge)
        self.in_edges[target_id].append(edge)
        self.all_edges.append(edge)

    def load_from_dataset(self, dataset_path: str | Path) -> TemporalGraph:
        """Load nodes and relationships from dataset directory."""
        path = Path(dataset_path)
        graph_dir = path / "graph"
        nodes_file = graph_dir / "nodes.csv"
        rels_file = graph_dir / "relationships.csv"

        if not nodes_file.exists() or not rels_file.exists():
            raise FileNotFoundError(f"Missing graph files in {graph_dir}")

        # 1. Load nodes
        df_nodes = pd.read_csv(nodes_file)
        for _, row in df_nodes.iterrows():
            n_id = str(row["node_id"])
            n_type = str(row["node_type"])
            props = {}
            if "properties" in row and pd.notna(row["properties"]):
                try:
                    props = json.loads(str(row["properties"]))
                except Exception:
                    props = {}
            self.add_node(n_id, n_type, properties=props)

        # 2. Load relationships
        df_rels = pd.read_csv(rels_file)
        for _, row in df_rels.iterrows():
            self.add_edge(
                source_id=str(row["source_id"]),
                source_type=str(row["source_type"]),
                relationship_type=str(row["relationship_type"]),
                target_id=str(row["target_id"]),
                target_type=str(row["target_type"]),
                first_seen=str(row["first_seen"]),
                last_seen=str(row["last_seen"]),
                event_count=int(row.get("event_count", 1)),
            )

        # Sort all_edges chronologically
        self.all_edges.sort(key=lambda e: e.first_seen)
        return self

    def get_neighbors_at(
        self,
        node_id: str,
        timestamp: datetime | str,
        edge_types: Set[str] | None = None,
        target_types: Set[str] | None = None,
        direction: str = "both",  # "out", "in", "both"
    ) -> List[Tuple[str, str, str]]:  # [(neighbor_id, neighbor_type, relationship_type)]
        """Retrieve point-in-time neighbors where edge.first_seen <= timestamp."""
        ts = _parse_ts(timestamp)
        results: List[Tuple[str, str, str]] = []
        seen_neighbors: Set[str] = set()

        # Outgoing edges
        if direction in ("out", "both"):
            for edge in self.out_edges.get(node_id, []):
                if edge.first_seen <= ts:
                    if edge_types is None or edge.relationship_type in edge_types:
                        if target_types is None or edge.target_type in target_types:
                            if edge.target_id not in seen_neighbors:
                                seen_neighbors.add(edge.target_id)
                                results.append((edge.target_id, edge.target_type, edge.relationship_type))

        # Incoming edges
        if direction in ("in", "both"):
            for edge in self.in_edges.get(node_id, []):
                if edge.first_seen <= ts:
                    if edge_types is None or edge.relationship_type in edge_types:
                        if target_types is None or edge.source_type in target_types:
                            if edge.source_id not in seen_neighbors:
                                seen_neighbors.add(edge.source_id)
                                results.append((edge.source_id, edge.source_type, edge.relationship_type))

        return results

    def get_shared_infrastructure_accounts(
        self,
        account_id: str,
        timestamp: datetime | str,
        intermediate_types: Set[str] | None = None,
    ) -> Dict[str, Set[str]]:
        """Find other accounts sharing intermediate entities (Device, Address, PaymentToken) at or before timestamp.

        Returns:
            Dict mapping intermediate_entity_id -> Set of sharing account_ids
        """
        ts = _parse_ts(timestamp)
        intermediates = intermediate_types or {"Device", "Address", "PaymentToken"}
        shared_map: Dict[str, Set[str]] = defaultdict(set)

        # 1. Find all intermediate entities linked to this account at <= ts
        direct_intermediates = self.get_neighbors_at(
            account_id,
            timestamp=ts,
            target_types=intermediates,
            direction="both",
        )

        # 2. For each intermediate entity, find other accounts linked to it at <= ts
        for entity_id, entity_type, _ in direct_intermediates:
            entity_accounts = self.get_neighbors_at(
                entity_id,
                timestamp=ts,
                target_types={"Account"},
                direction="both",
            )
            for acc_id, _, _ in entity_accounts:
                if acc_id != account_id:
                    shared_map[entity_id].add(acc_id)

        return dict(shared_map)

    def get_ego_network_at(
        self,
        seed_node_id: str,
        timestamp: datetime | str,
        max_hops: int = 2,
    ) -> Tuple[Set[str], List[TemporalEdge]]:
        """Extract point-in-time k-hop ego network around seed node at <= timestamp."""
        ts = _parse_ts(timestamp)
        visited_nodes: Set[str] = {seed_node_id}
        frontier: Set[str] = {seed_node_id}
        subgraph_edges: List[TemporalEdge] = []
        seen_edge_keys: Set[Tuple[str, str, str]] = set()

        for _ in range(max_hops):
            next_frontier: Set[str] = set()
            for current_node in frontier:
                # Outgoing
                for edge in self.out_edges.get(current_node, []):
                    if edge.first_seen <= ts:
                        edge_key = (edge.source_id, edge.relationship_type, edge.target_id)
                        if edge_key not in seen_edge_keys:
                            seen_edge_keys.add(edge_key)
                            subgraph_edges.append(edge)
                        if edge.target_id not in visited_nodes:
                            visited_nodes.add(edge.target_id)
                            next_frontier.add(edge.target_id)

                # Incoming
                for edge in self.in_edges.get(current_node, []):
                    if edge.first_seen <= ts:
                        edge_key = (edge.source_id, edge.relationship_type, edge.target_id)
                        if edge_key not in seen_edge_keys:
                            seen_edge_keys.add(edge_key)
                            subgraph_edges.append(edge)
                        if edge.source_id not in visited_nodes:
                            visited_nodes.add(edge.source_id)
                            next_frontier.add(edge.source_id)

            frontier = next_frontier
            if not frontier:
                break

        return visited_nodes, subgraph_edges
