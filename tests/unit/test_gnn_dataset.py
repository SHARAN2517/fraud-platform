"""Unit tests for Point-in-Time Heterogeneous GNN dataset and inductive feature encoding."""

from datetime import datetime, timezone
import pytest
import torch

from src.graph.temporal_graph import TemporalGraph
from src.models.gnn.dataset import HeteroFeatureEncoder, PointInTimeHeteroGraphDataset


def test_inductive_feature_encoding_and_dimensions():
    """Verify that node features are encoded purely from entity attributes without static embedding tables."""
    encoder = HeteroFeatureEncoder()
    encoder.os_vocab = {"Android": 0, "iOS": 1, "Windows": 2}
    encoder.country_vocab = {"US": 0, "GB": 1, "IN": 2}
    encoder.token_type_vocab = {"credit_card": 0, "digital_wallet": 1}
    encoder.is_fitted = True

    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Encode Account
    acc_vec = encoder.encode_account({"mfa_enabled": True, "status": "active"}, t0, t0)
    assert len(acc_vec) == 4
    assert acc_vec[0] == 1.0  # mfa
    assert acc_vec[1] == 1.0  # status active

    # Encode Device
    dev_vec = encoder.encode_device({"is_emulator_flag": True, "os": "Android"})
    assert len(dev_vec) == 4
    assert dev_vec[0] == 1.0  # is_emulator
    assert dev_vec[1] == 1.0  # Android one-hot

    # Encode Address
    addr_vec = encoder.encode_address({"is_freight_forwarder_flag": False, "country": "US"})
    assert len(addr_vec) == 4
    assert addr_vec[0] == 0.0  # not freight forwarder
    assert addr_vec[1] == 1.0  # US one-hot


def test_point_in_time_snapshot_construction():
    """Verify that snapshot only includes entities and edges observed at or before timestamp T."""
    graph = TemporalGraph()
    encoder = HeteroFeatureEncoder()
    encoder.os_vocab = {"Android": 0}
    encoder.country_vocab = {"US": 0}
    encoder.token_type_vocab = {"credit_card": 0}
    encoder.is_fitted = True

    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 1, 14, 0, 0, tzinfo=timezone.utc)

    graph.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-2", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t2, last_seen=t2)

    ds = PointInTimeHeteroGraphDataset(graph, encoder)
    snap_t1 = ds.build_snapshot_at(t1)

    assert "ACC-1" in snap_t1.node_id_to_idx["Account"]
    assert "ACC-2" not in snap_t1.node_id_to_idx["Account"]
    assert snap_t1.edge_indices[("Account", "USED_DEVICE", "Device")].shape[1] == 1
