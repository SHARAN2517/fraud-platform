"""Unit tests for graph topological feature extraction."""

from datetime import datetime, timezone
import pytest

from src.graph.features import GraphFeatureExtractor
from src.graph.temporal_graph import TemporalGraph


def test_graph_feature_vector_metrics():
    """Verify calculated degrees, bipartite sharing, and ego metrics."""
    graph = TemporalGraph()
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    graph.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-2", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-3", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)

    extractor = GraphFeatureExtractor(graph)
    feat_vec = extractor.extract_features_for_transaction(
        transaction_id="TXN-1",
        account_id="ACC-1",
        timestamp=t0,
        device_id="DEV-1",
    )

    assert feat_vec.graph_device_account_degree == 3
    assert feat_vec.graph_max_shared_device_accounts == 2
    assert feat_vec.graph_is_shared_device_cluster == 1
    assert feat_vec.graph_total_shared_entity_peers == 2
    assert feat_vec.graph_ego_node_count_2hop >= 4
