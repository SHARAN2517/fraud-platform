"""Point-in-time heterogeneous graph dataset and inductive tensor representations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch

from src.graph.temporal_graph import TemporalEdge, TemporalGraph, _parse_ts


@dataclass
class HeteroNodeFeatures:
    """Inductive node feature matrices for heterogeneous entity types."""
    account_features: torch.Tensor       # Shape: [N_accounts, D_account]
    device_features: torch.Tensor        # Shape: [N_devices, D_device]
    address_features: torch.Tensor       # Shape: [N_addresses, D_address]
    token_features: torch.Tensor         # Shape: [N_tokens, D_token]
    merchant_features: torch.Tensor      # Shape: [N_merchants, D_merchant]


@dataclass
class HeteroGraphSnapshot:
    """Point-in-time heterogeneous graph snapshot at timestamp T."""
    timestamp: datetime
    # Map entity_type -> dict(entity_id -> local_index)
    node_id_to_idx: Dict[str, Dict[str, int]]
    node_features: HeteroNodeFeatures
    # Map (src_type, rel_type, dst_type) -> torch.Tensor of shape [2, E]
    edge_indices: Dict[Tuple[str, str, str], torch.Tensor]


class HeteroFeatureEncoder:
    """Inductive node attribute encoder fitted strictly on training data."""

    def __init__(self) -> None:
        self.os_vocab: Dict[str, int] = {}
        self.country_vocab: Dict[str, int] = {}
        self.token_type_vocab: Dict[str, int] = {}
        self.merchant_risk_vocab: Dict[str, int] = {"low": 0, "standard": 1, "elevated": 2, "high": 3}
        self.is_fitted: bool = False

    def fit_from_dataset(self, dataset_path: str | Path) -> HeteroFeatureEncoder:
        """Fit categorical vocabularies strictly on initial entities."""
        path = Path(dataset_path)

        # 1. Devices OS
        df_dev = pd.read_csv(path / "sql" / "devices.csv")
        unique_os = sorted(df_dev["os"].dropna().astype(str).unique())
        self.os_vocab = {v: i for i, v in enumerate(unique_os)}

        # 2. Addresses Country
        df_addr = pd.read_csv(path / "sql" / "addresses.csv")
        unique_countries = sorted(df_addr["country"].dropna().astype(str).unique())
        self.country_vocab = {v: i for i, v in enumerate(unique_countries)}

        # 3. Payment Token Types
        df_pay = pd.read_csv(path / "sql" / "payment_tokens.csv")
        unique_tokens = sorted(df_pay["token_type"].dropna().astype(str).unique())
        self.token_type_vocab = {v: i for i, v in enumerate(unique_tokens)}

        self.is_fitted = True
        return self

    def encode_account(self, props: Dict[str, Any], first_seen: Optional[datetime], query_ts: datetime) -> np.ndarray:
        """Encode account attributes: [mfa_enabled (0/1), status_active (0/1), age_days, is_new (<7d)]."""
        mfa = 1.0 if props.get("mfa_enabled", False) else 0.0
        status_active = 1.0 if props.get("status", "active") == "active" else 0.0
        age_days = 0.0
        is_new = 1.0
        if first_seen:
            diff = (query_ts - first_seen).total_seconds() / 86400.0
            age_days = max(0.0, diff)
            is_new = 1.0 if age_days < 7.0 else 0.0
        # Standardize age_days roughly with log1p
        return np.array([mfa, status_active, np.log1p(age_days), is_new], dtype=np.float32)

    def encode_device(self, props: Dict[str, Any]) -> np.ndarray:
        """Encode device attributes: [is_emulator (0/1), os_one_hot (len: os_vocab)]."""
        is_emu = 1.0 if props.get("is_emulator_flag", False) else 0.0
        os_str = str(props.get("os", "unknown"))
        os_idx = self.os_vocab.get(os_str, -1)
        os_one_hot = np.zeros(max(1, len(self.os_vocab)), dtype=np.float32)
        if 0 <= os_idx < len(os_one_hot):
            os_one_hot[os_idx] = 1.0
        return np.concatenate([[is_emu], os_one_hot])

    def encode_address(self, props: Dict[str, Any]) -> np.ndarray:
        """Encode address attributes: [is_freight_forwarder (0/1), country_one_hot]."""
        is_ff = 1.0 if props.get("is_freight_forwarder_flag", False) else 0.0
        c_str = str(props.get("country", "unknown"))
        c_idx = self.country_vocab.get(c_str, -1)
        c_one_hot = np.zeros(max(1, len(self.country_vocab)), dtype=np.float32)
        if 0 <= c_idx < len(c_one_hot):
            c_one_hot[c_idx] = 1.0
        return np.concatenate([[is_ff], c_one_hot])

    def encode_payment_token(self, props: Dict[str, Any]) -> np.ndarray:
        """Encode payment token attributes: [token_type_one_hot]."""
        t_str = str(props.get("token_type", "unknown"))
        t_idx = self.token_type_vocab.get(t_str, -1)
        t_one_hot = np.zeros(max(1, len(self.token_type_vocab)), dtype=np.float32)
        if 0 <= t_idx < len(t_one_hot):
            t_one_hot[t_idx] = 1.0
        return t_one_hot

    def encode_merchant(self, props: Dict[str, Any]) -> np.ndarray:
        """Encode merchant attributes: [risk_tier_encoded (0-3)]."""
        risk_str = str(props.get("risk_tier", "standard"))
        r_val = float(self.merchant_risk_vocab.get(risk_str, 1)) / 3.0
        return np.array([r_val], dtype=np.float32)


class PointInTimeHeteroGraphDataset:
    """Constructs point-in-time heterogeneous subgraphs and batches for training and evaluation."""

    def __init__(
        self,
        graph: TemporalGraph,
        encoder: HeteroFeatureEncoder,
    ) -> None:
        self.graph = graph
        self.encoder = encoder

    def build_snapshot_at(self, timestamp: datetime | str) -> HeteroGraphSnapshot:
        """Construct full point-in-time heterogeneous graph snapshot at timestamp <= T."""
        ts = _parse_ts(timestamp)

        # 1. Filter active nodes and partition by type
        node_id_to_idx: Dict[str, Dict[str, int]] = {
            "Account": {},
            "Device": {},
            "Address": {},
            "PaymentToken": {},
            "Merchant": {},
        }

        # Collect active nodes observed <= ts
        for node_id, node in self.graph.nodes.items():
            if node.node_type in node_id_to_idx:
                if node.first_seen is None or node.first_seen <= ts:
                    local_idx = len(node_id_to_idx[node.node_type])
                    node_id_to_idx[node.node_type][node_id] = local_idx

        # 2. Build inductive node feature matrices
        feat_accs = [
            self.encoder.encode_account(self.graph.nodes[n_id].properties, self.graph.nodes[n_id].first_seen, ts)
            for n_id in node_id_to_idx["Account"]
        ]
        feat_devs = [
            self.encoder.encode_device(self.graph.nodes[n_id].properties)
            for n_id in node_id_to_idx["Device"]
        ]
        feat_addrs = [
            self.encoder.encode_address(self.graph.nodes[n_id].properties)
            for n_id in node_id_to_idx["Address"]
        ]
        feat_toks = [
            self.encoder.encode_payment_token(self.graph.nodes[n_id].properties)
            for n_id in node_id_to_idx["PaymentToken"]
        ]
        feat_merchs = [
            self.encoder.encode_merchant(self.graph.nodes[n_id].properties)
            for n_id in node_id_to_idx["Merchant"]
        ]

        d_acc = len(feat_accs[0]) if feat_accs else 4
        d_dev = len(feat_devs[0]) if feat_devs else 6
        d_addr = len(feat_addrs[0]) if feat_addrs else 6
        d_tok = len(feat_toks[0]) if feat_toks else 5
        d_merch = len(feat_merchs[0]) if feat_merchs else 1

        node_features = HeteroNodeFeatures(
            account_features=torch.tensor(np.array(feat_accs) if feat_accs else np.zeros((0, d_acc)), dtype=torch.float32),
            device_features=torch.tensor(np.array(feat_devs) if feat_devs else np.zeros((0, d_dev)), dtype=torch.float32),
            address_features=torch.tensor(np.array(feat_addrs) if feat_addrs else np.zeros((0, d_addr)), dtype=torch.float32),
            token_features=torch.tensor(np.array(feat_toks) if feat_toks else np.zeros((0, d_tok)), dtype=torch.float32),
            merchant_features=torch.tensor(np.array(feat_merchs) if feat_merchs else np.zeros((0, d_merch)), dtype=torch.float32),
        )

        # 3. Build primitive edge index tensors
        edge_lists: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = defaultdict(list)

        # Relation definitions (Primitive only)
        # Account -> Device & Device -> Account
        # Account -> Address & Address -> Account
        # Account -> PaymentToken & PaymentToken -> Account
        # Account -> Merchant & Merchant -> Account

        for edge in self.graph.all_edges:
            if edge.first_seen > ts:
                break  # all_edges is sorted chronologically

            src_type = edge.source_type
            tgt_type = edge.target_type

            if src_type in node_id_to_idx and tgt_type in node_id_to_idx:
                src_map = node_id_to_idx[src_type]
                tgt_map = node_id_to_idx[tgt_type]

                if edge.source_id in src_map and edge.target_id in tgt_map:
                    u = src_map[edge.source_id]
                    v = tgt_map[edge.target_id]

                    if src_type == "Account" and tgt_type == "Device":
                        edge_lists[("Account", "USED_DEVICE", "Device")].append((u, v))
                        edge_lists[("Device", "USED_BY", "Account")].append((v, u))
                    elif src_type == "Account" and tgt_type == "Address":
                        edge_lists[("Account", "ASSOCIATED_ADDRESS", "Address")].append((u, v))
                        edge_lists[("Address", "ASSOCIATED_WITH", "Account")].append((v, u))
                    elif src_type == "Account" and tgt_type == "PaymentToken":
                        edge_lists[("Account", "USES_TOKEN", "PaymentToken")].append((u, v))
                        edge_lists[("PaymentToken", "USED_BY", "Account")].append((v, u))
                    elif src_type == "Account" and tgt_type == "Merchant":
                        edge_lists[("Account", "PURCHASED_AT", "Merchant")].append((u, v))
                        edge_lists[("Merchant", "SERVED_ACCOUNT", "Account")].append((v, u))

        edge_indices: Dict[Tuple[str, str, str], torch.Tensor] = {}
        for rel_key, pairs in edge_lists.items():
            if pairs:
                arr = np.array(pairs, dtype=np.int64).T
                edge_indices[rel_key] = torch.tensor(arr, dtype=torch.long)
            else:
                edge_indices[rel_key] = torch.zeros((2, 0), dtype=torch.long)

        return HeteroGraphSnapshot(
            timestamp=ts,
            node_id_to_idx=node_id_to_idx,
            node_features=node_features,
            edge_indices=edge_indices,
        )
