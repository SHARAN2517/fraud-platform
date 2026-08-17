"""Adversarial temporal leakage and inductive capability tests for Heterogeneous GNNs."""

from datetime import datetime, timezone
import numpy as np
import pytest
import torch

from src.graph.temporal_graph import TemporalGraph
from src.models.gnn.config import GNNArchitectureConfig
from src.models.gnn.dataset import HeteroFeatureEncoder, PointInTimeHeteroGraphDataset
from src.models.gnn.model import PointInTimeHeteroGNN


def test_adversarial_future_edge_and_node_isolation():
    """Verify that adding future nodes or edges (T+10h) produces bit-for-bit identical embeddings at T."""
    torch.manual_seed(42)
    encoder = HeteroFeatureEncoder()
    encoder.os_vocab = {"Android": 0, "iOS": 1}
    encoder.country_vocab = {"US": 0}
    encoder.token_type_vocab = {"credit_card": 0}
    encoder.is_fitted = True

    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t_future = datetime(2025, 1, 1, 20, 0, 0, tzinfo=timezone.utc)

    # Graph Clean: Only past edges
    graph_clean = TemporalGraph()
    graph_clean.add_node("ACC-1", "Account", first_seen=t0, properties={"mfa_enabled": True, "status": "active"})
    graph_clean.add_node("DEV-1", "Device", first_seen=t0, properties={"is_emulator_flag": False, "os": "Android"})
    graph_clean.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)

    # Graph Adversarial: Contains future edge and future account at T+10h
    graph_adv = TemporalGraph()
    graph_adv.add_node("ACC-1", "Account", first_seen=t0, properties={"mfa_enabled": True, "status": "active"})
    graph_adv.add_node("DEV-1", "Device", first_seen=t0, properties={"is_emulator_flag": False, "os": "Android"})
    graph_adv.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)

    graph_adv.add_node("ACC-2_FUTURE", "Account", first_seen=t_future, properties={"mfa_enabled": False, "status": "active"})
    graph_adv.add_edge("ACC-2_FUTURE", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t_future, last_seen=t_future)

    ds_clean = PointInTimeHeteroGraphDataset(graph_clean, encoder)
    ds_adv = PointInTimeHeteroGraphDataset(graph_adv, encoder)

    snap_clean = ds_clean.build_snapshot_at(t0)
    snap_adv = ds_adv.build_snapshot_at(t0)

    relations = [("Account", "USED_DEVICE", "Device"), ("Device", "USED_BY", "Account")]
    in_dims = {
        "Account": snap_clean.node_features.account_features.shape[1],
        "Device": snap_clean.node_features.device_features.shape[1],
        "Address": snap_clean.node_features.address_features.shape[1],
        "PaymentToken": snap_clean.node_features.token_features.shape[1],
        "Merchant": snap_clean.node_features.merchant_features.shape[1],
    }

    model = PointInTimeHeteroGNN(node_in_dims=in_dims, relations=relations, config=GNNArchitectureConfig(embedding_dim=16, dropout=0.0))
    model.eval()

    with torch.no_grad():
        emb_clean = model.encode_nodes(snap_clean)["Account"]
        emb_adv = model.encode_nodes(snap_adv)["Account"]

    # Must be bit-for-bit identical
    np.testing.assert_allclose(emb_clean.numpy(), emb_adv.numpy(), rtol=1e-6, atol=1e-6)


def test_inductive_new_unseen_entity_capability():
    """Verify that the model can embed an unseen entity without retraining or index out of bounds."""
    torch.manual_seed(42)
    encoder = HeteroFeatureEncoder()
    encoder.os_vocab = {"Android": 0}
    encoder.country_vocab = {"US": 0}
    encoder.token_type_vocab = {"credit_card": 0}
    encoder.is_fitted = True

    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    graph = TemporalGraph()
    graph.add_node("ACC-NEW-UNSEEN", "Account", first_seen=t0, properties={"mfa_enabled": False, "status": "active"})
    graph.add_node("DEV-NEW-UNSEEN", "Device", first_seen=t0, properties={"is_emulator_flag": True, "os": "Android"})
    graph.add_edge("ACC-NEW-UNSEEN", "Account", "USED_DEVICE", "DEV-NEW-UNSEEN", "Device", first_seen=t0, last_seen=t0)

    ds = PointInTimeHeteroGraphDataset(graph, encoder)
    snap = ds.build_snapshot_at(t0)

    relations = [("Account", "USED_DEVICE", "Device"), ("Device", "USED_BY", "Account")]
    in_dims = {
        "Account": snap.node_features.account_features.shape[1],
        "Device": snap.node_features.device_features.shape[1],
        "Address": snap.node_features.address_features.shape[1],
        "PaymentToken": snap.node_features.token_features.shape[1],
        "Merchant": snap.node_features.merchant_features.shape[1],
    }

    model = PointInTimeHeteroGNN(node_in_dims=in_dims, relations=relations, config=GNNArchitectureConfig(embedding_dim=16, dropout=0.0))
    model.eval()

    with torch.no_grad():
        emb = model.encode_nodes(snap)["Account"]

    assert emb.shape == (1, 16)
    assert not torch.isnan(emb).any()
