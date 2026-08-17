"""Quantitative embedding space topology analysis and metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.models.gnn.config import EmbeddingAnalysisConfig


@dataclass
class ClusterTopologyMetrics:
    """Quantitative geometric metrics for a cluster in GNN latent space."""
    pattern_name: str
    sample_count: int
    intra_cluster_mean_distance: float
    distance_to_legitimate_center: float
    nearest_neighbor_purity: float


@dataclass
class LatentSpaceAnalysisReport:
    """Full quantitative report on GNN embedding space topology."""
    overall_silhouette_score: float
    cluster_metrics: List[ClusterTopologyMetrics]
    household_sharing_vs_fraud_ring_distance: float


class LatentTopologyAnalyzer:
    """Computes quantitative geometric clustering and separation metrics in GNN latent space."""

    def __init__(self, config: EmbeddingAnalysisConfig | None = None) -> None:
        self.config = config or EmbeddingAnalysisConfig()

    def analyze_embeddings(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        patterns: pd.Series | np.ndarray,
        is_shared_legit_mask: Optional[np.ndarray] = None,
    ) -> LatentSpaceAnalysisReport:
        """Calculate intra/inter-class distances, silhouette score, and cluster purities."""
        # Sanitize embeddings
        embs = np.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        # Normalize to unit sphere with epsilon for cosine stability
        embs = embs / np.clip(norms, a_min=1e-7, a_max=None)

        # 1. Silhouette score on binary fraud vs legitimate
        try:
            sil_score = float(silhouette_score(embs, labels, metric="cosine"))
        except Exception:
            sil_score = 0.0

        # 2. Pattern-level cluster metrics
        pattern_arr = np.array(patterns, dtype=str)
        legit_mask = (labels == 0)
        legit_center = np.mean(embs[legit_mask], axis=0, keepdims=True) if np.sum(legit_mask) > 0 else np.zeros((1, embs.shape[1]))

        # Fit nearest neighbors for purity evaluation
        k = min(self.config.k_neighbors, len(embs) - 1)
        nn_model = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(embs)
        distances, indices = nn_model.kneighbors(embs)

        unique_patterns = sorted(set(pattern_arr[pattern_arr != "nan"]) - {""})
        cluster_metrics: List[ClusterTopologyMetrics] = []

        for pat in unique_patterns:
            mask = (pattern_arr == pat)
            n_samples = int(np.sum(mask))
            if n_samples == 0:
                continue

            pat_embs = embs[mask]

            # Intra-cluster mean pairwise cosine distance
            if n_samples > 1:
                p_dist = pairwise_distances(pat_embs, metric="cosine")
                intra_dist = float(np.sum(p_dist) / (n_samples * (n_samples - 1)))
            else:
                intra_dist = 0.0

            # Distance from pattern center to legitimate center
            pat_center = np.mean(pat_embs, axis=0, keepdims=True)
            dist_to_legit = float(pairwise_distances(pat_center, legit_center, metric="cosine")[0, 0])

            # Nearest-neighbor purity: fraction of k-NN sharing the same label / pattern
            purity_scores: List[float] = []
            pat_indices_set = set(np.where(mask)[0])
            for idx in np.where(mask)[0]:
                neighbor_idxs = set(indices[idx, 1:])  # Exclude self
                shared_count = len(neighbor_idxs & pat_indices_set)
                purity_scores.append(shared_count / k)

            avg_purity = float(np.mean(purity_scores)) if purity_scores else 0.0

            cluster_metrics.append(ClusterTopologyMetrics(
                pattern_name=pat,
                sample_count=n_samples,
                intra_cluster_mean_distance=round(intra_dist, 4),
                distance_to_legitimate_center=round(dist_to_legit, 4),
                nearest_neighbor_purity=round(avg_purity, 4),
            ))

        # 3. Separation between household sharing accounts and fraud ring accounts
        household_vs_ring_dist = 0.0
        ring_mask = (pattern_arr == "fraud_ring")
        if is_shared_legit_mask is not None and np.sum(is_shared_legit_mask) > 0 and np.sum(ring_mask) > 0:
            household_center = np.mean(embs[is_shared_legit_mask], axis=0, keepdims=True)
            ring_center = np.mean(embs[ring_mask], axis=0, keepdims=True)
            household_vs_ring_dist = float(pairwise_distances(household_center, ring_center, metric="cosine")[0, 0])

        return LatentSpaceAnalysisReport(
            overall_silhouette_score=round(sil_score, 4),
            cluster_metrics=cluster_metrics,
            household_sharing_vs_fraud_ring_distance=round(household_vs_ring_dist, 4),
        )
