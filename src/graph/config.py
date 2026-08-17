"""Configuration settings and parameters for Phase 6 Temporal Graph Intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class TemporalGraphConfig:
    """Settings for point-in-time temporal graph slicing."""
    edge_decay_half_life_days: float = 30.0
    max_hops: int = 2
    max_neighbors_per_hop: int = 50
    bipartite_entity_types: List[str] = field(
        default_factory=lambda: ["Device", "Address", "PaymentToken", "IPNetwork", "Merchant", "Seller"]
    )


@dataclass
class GraphFeatureConfig:
    """Settings for graph topological feature extraction."""
    compute_pagerank: bool = True
    pagerank_alpha: float = 0.85
    pagerank_max_iter: int = 50
    pagerank_tol: float = 1e-4
    velocity_windows_hours: List[int] = field(default_factory=lambda: [1, 24, 168])  # 1h, 24h, 7d
    shared_cluster_min_size: int = 3


@dataclass
class CommunityConfig:
    """Settings for connected components and community detection."""
    min_community_size: int = 2
    max_community_size: int = 100
    entropy_epsilon: float = 1e-7


@dataclass
class GraphAnomalyConfig:
    """Settings for graph anomaly detection and fraud ring scoring."""
    fraud_ring_weight: float = 0.40
    mule_topology_weight: float = 0.35
    promo_abuse_weight: float = 0.25
    isolation_contamination: float = 0.05
    n_estimators: int = 150
    random_state: int = 42


@dataclass
class Phase6Config:
    """Master configuration for the Phase 6 Graph Intelligence Subsystem."""
    dataset_path: str = "data/datasets/dev_1k"
    output_dir: str = "models/phase6"
    random_seed: int = 42
    temporal_graph: TemporalGraphConfig = field(default_factory=TemporalGraphConfig)
    features: GraphFeatureConfig = field(default_factory=GraphFeatureConfig)
    communities: CommunityConfig = field(default_factory=CommunityConfig)
    anomaly: GraphAnomalyConfig = field(default_factory=GraphAnomalyConfig)
