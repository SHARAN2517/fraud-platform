"""Graph relational subgraph attribution and entity sharing classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.graph.temporal_graph import TemporalGraph, _parse_ts


@dataclass
class SharedEntityDetail:
    """Detailed attribution of an intermediate shared entity."""
    entity_type: str                  # "Device", "Address", "PaymentToken"
    entity_id: str
    num_linked_accounts: int
    linked_account_ids: List[str]
    sharing_classification: str       # "BENIGN_SHARED_ENTITY" or "SUSPICIOUS_SHARED_ENTITY"
    risk_indicators: List[str]        # e.g., ["EMULATOR_DEVICE", "FREIGHT_FORWARDER", "HIGH_FAN_OUT"]


@dataclass
class GraphSubgraphExplanation:
    """Full point-in-time relational subgraph attribution for a transaction."""
    account_id: str
    transaction_id: str
    transaction_timestamp: str
    graph_anomaly_score: float
    is_point_in_time_valid: bool
    total_shared_entities: int
    shared_entities: List[SharedEntityDetail]
    connected_component_size: int
    is_fraud_ring_suspected: bool
    graph_narrative: str


class GraphRelationalExplainer:
    """Extracts causal ego-networks and distinguishes benign sharing from coordinated fraud rings."""

    def __init__(self, temporal_graph: TemporalGraph) -> None:
        self.graph = temporal_graph

    def explain_transaction_graph(
        self,
        account_id: str,
        transaction_id: str,
        transaction_timestamp: str | datetime,
        graph_score: float,
        graph_features: Dict[str, Any] | None = None,
    ) -> GraphSubgraphExplanation:
        """Extract point-in-time relational connections and classify shared entities."""
        ts = _parse_ts(transaction_timestamp)
        g_feat = graph_features or {}

        # 1. Query Point-in-Time Shared Infrastructure Map
        shared_map = self.graph.get_shared_infrastructure_accounts(
            account_id=account_id,
            timestamp=ts,
            intermediate_types={"Device", "Address", "PaymentToken"},
        )

        shared_details: List[SharedEntityDetail] = []
        is_ring = False

        for inter_id, sharing_accs in shared_map.items():
            inter_node = self.graph.nodes.get(inter_id)
            n_type = inter_node.node_type if inter_node else "Unknown"
            # Total accounts sharing this node is peers + current account
            count = len(sharing_accs) + 1

            if count > 1:  # Shared across multiple accounts
                indicators: List[str] = []
                props = inter_node.properties if inter_node else {}

                if props.get("is_emulator_flag", False):
                    indicators.append("EMULATOR_DEVICE")
                if props.get("is_freight_forwarder_flag", False):
                    indicators.append("FREIGHT_FORWARDER_ADDRESS")
                if count >= 3:
                    indicators.append(f"HIGH_FAN_OUT_{count}_ACCOUNTS")

                # Classification rule: Benign (<= 2 accounts, normal residential) vs Suspicious (>= 3 or emulator/FF)
                if indicators or count >= 3 or graph_score >= 0.70:
                    classification = "SUSPICIOUS_SHARED_ENTITY"
                    is_ring = True
                else:
                    classification = "BENIGN_SHARED_ENTITY"

                all_linked = sorted(list(sharing_accs) + [account_id])
                shared_details.append(SharedEntityDetail(
                    entity_type=n_type,
                    entity_id=inter_id,
                    num_linked_accounts=count,
                    linked_account_ids=all_linked,
                    sharing_classification=classification,
                    risk_indicators=indicators,
                ))

        # 2. Assemble descriptive graph narrative
        if is_ring:
            narrative = (
                f"Account {account_id} is embedded in a dense relational cluster with "
                f"{len(shared_details)} shared infrastructure nodes exhibiting multi-account convergence."
            )
        elif shared_details:
            narrative = (
                f"Account {account_id} shares infrastructure with {len(shared_details)} benign household/peer entities."
            )
        else:
            narrative = f"Account {account_id} operates on isolated, unique infrastructure."

        comp_size = int(g_feat.get("community_connected_component_size", len(shared_details) + 1))

        return GraphSubgraphExplanation(
            account_id=account_id,
            transaction_id=transaction_id,
            transaction_timestamp=str(ts),
            graph_anomaly_score=round(graph_score, 4),
            is_point_in_time_valid=True,
            total_shared_entities=len(shared_details),
            shared_entities=shared_details,
            connected_component_size=comp_size,
            is_fraud_ring_suspected=is_ring,
            graph_narrative=narrative,
        )
