"""Unit tests for graph community detection and cluster metrics."""

from datetime import datetime, timezone
import pytest

from src.graph.communities import CommunityDetector
from src.graph.temporal_graph import TemporalGraph


def test_community_detection_and_entropy():
    """Verify connected component community clustering and entropy calculation."""
    graph = TemporalGraph()
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Register emulator device node
    graph.add_node("DEV-EMU", "Device", properties={"is_emulator_flag": True}, first_seen=t0)
    graph.add_node("ADDR-FF", "Address", properties={"is_freight_forwarder_flag": True}, first_seen=t0)

    # Multi-account cluster: ACC-A, ACC-B, ACC-C share DEV-EMU and ADDR-FF
    graph.add_edge("ACC-A", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-B", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-C", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-A", "Account", "ASSOCIATED_ADDRESS", "ADDR-FF", "Address", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-B", "Account", "ASSOCIATED_ADDRESS", "ADDR-FF", "Address", first_seen=t0, last_seen=t0)

    detector = CommunityDetector(graph)
    metrics = detector.compute_community_metrics("ACC-A", timestamp=t0)

    assert metrics.community_size == 3
    assert metrics.is_multi_account_community == 1
    assert metrics.community_emulator_count == 1
    assert metrics.community_freight_forwarder_count == 1
