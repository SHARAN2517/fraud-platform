"""Unit tests for point-in-time temporal graph engine."""

from datetime import datetime, timezone
import pytest

from src.graph.temporal_graph import TemporalGraph


def test_temporal_graph_point_in_time_slicing():
    """Verify that neighbors query strictly respects point-in-time timestamp."""
    graph = TemporalGraph()
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 1, 14, 0, 0, tzinfo=timezone.utc)

    graph.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-2", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t2, last_seen=t2)

    # At t1, ACC-1 is on DEV-1, but ACC-2 is NOT on DEV-1 yet
    dev1_accs_at_t1 = graph.get_neighbors_at("DEV-1", timestamp=t1, target_types={"Account"})
    assert len(dev1_accs_at_t1) == 1
    assert dev1_accs_at_t1[0][0] == "ACC-1"

    # At t2, both ACC-1 and ACC-2 are on DEV-1
    dev1_accs_at_t2 = graph.get_neighbors_at("DEV-1", timestamp=t2, target_types={"Account"})
    assert len(dev1_accs_at_t2) == 2


def test_ego_network_extraction():
    """Verify 2-hop ego network extraction."""
    graph = TemporalGraph()
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    graph.add_edge("ACC-1", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-2", "Account", "USED_DEVICE", "DEV-1", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-2", "Account", "ASSOCIATED_ADDRESS", "ADDR-1", "Address", first_seen=t0, last_seen=t0)
    nodes_2hop, edges_2hop = graph.get_ego_network_at("ACC-1", timestamp=t0, max_hops=2)
    assert "ACC-1" in nodes_2hop
    assert "DEV-1" in nodes_2hop
    assert "ACC-2" in nodes_2hop
    assert len(edges_2hop) >= 2

    nodes_3hop, edges_3hop = graph.get_ego_network_at("ACC-1", timestamp=t0, max_hops=3)
    assert "ADDR-1" in nodes_3hop
    assert len(edges_3hop) >= 3
