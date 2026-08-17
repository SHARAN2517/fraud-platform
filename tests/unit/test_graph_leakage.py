"""Adversarial temporal leakage test suite for Phase 6 Graph Intelligence."""

from datetime import datetime, timezone
import pytest

from src.graph.features import GraphFeatureExtractor
from src.graph.temporal_graph import TemporalGraph


def test_adversarial_future_edge_insertion_isolation():
    """Verify that adding a future edge at T+10h has zero effect on features computed at T."""
    graph = TemporalGraph()
    t_now = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_future = datetime(2025, 1, 1, 22, 0, 0, tzinfo=timezone.utc)

    # Past edges
    graph.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t_now, last_seen=t_now)

    extractor = GraphFeatureExtractor(graph)
    feat_before = extractor.extract_features_for_transaction("TXN-1", "ACC-1", timestamp=t_now, device_id="DEV-1")

    # Insert future malicious edge linking 10 new accounts to DEV-1 at T_future
    for i in range(10):
        graph.add_edge(f"ACC-FRAUD-{i}", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t_future, last_seen=t_future)

    feat_after = extractor.extract_features_for_transaction("TXN-1", "ACC-1", timestamp=t_now, device_id="DEV-1")

    assert feat_before.graph_device_account_degree == feat_after.graph_device_account_degree == 1
    assert feat_before.graph_max_shared_device_accounts == feat_after.graph_max_shared_device_accounts == 0
    assert feat_before.graph_is_shared_device_cluster == feat_after.graph_is_shared_device_cluster == 0
