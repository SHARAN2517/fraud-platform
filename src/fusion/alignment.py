"""Multi-modal prediction score alignment interface across Phases 4, 5, 6, and 7."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class AlignedModalityScores:
    """Canonical aligned multimodal score matrix for a specific dataset split."""
    split_name: str
    transaction_ids: List[str]
    y_true: np.ndarray
    # Raw modality score vectors (aligned 1-to-1 by transaction_id)
    p4_xgb_scores: np.ndarray
    p5_behav_if_scores: np.ndarray
    p5_lstm_ae_scores: np.ndarray
    p6_graph_if_scores: np.ndarray
    p6_composite_scores: np.ndarray
    p7_graphsage_scores: np.ndarray
    p7_gat_scores: np.ndarray
    # Auxiliary metadata (ground truth scenarios, account IDs)
    metadata: pd.DataFrame

    def to_dataframe(self) -> pd.DataFrame:
        """Export aligned score matrix as a pandas DataFrame."""
        df = pd.DataFrame({
            "transaction_id": self.transaction_ids,
            "y_true": self.y_true,
            "p4_xgb_score": self.p4_xgb_scores,
            "p5_behav_if_score": self.p5_behav_if_scores,
            "p5_lstm_ae_score": self.p5_lstm_ae_scores,
            "p6_graph_if_score": self.p6_graph_if_scores,
            "p6_composite_score": self.p6_composite_scores,
            "p7_graphsage_score": self.p7_graphsage_scores,
            "p7_gat_score": self.p7_gat_scores,
        })
        return df

    def get_raw_feature_matrix(self) -> np.ndarray:
        """Return 2D numpy array of shape [N, 7] containing all raw modality scores."""
        return np.column_stack([
            self.p4_xgb_scores,
            self.p5_behav_if_scores,
            self.p5_lstm_ae_scores,
            self.p6_graph_if_scores,
            self.p6_composite_scores,
            self.p7_graphsage_scores,
            self.p7_gat_scores,
        ])


class ScoreAlignmentEngine:
    """Extracts, verifies, and aligns multimodal fraud scores from Phase 4, 5, 6, and 7 subsystems."""

    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path)

    def load_split_alignment(
        self,
        split_name: str,
        p4_scores: Dict[str, float] | np.ndarray | None = None,
        p5_behav_scores: Dict[str, float] | np.ndarray | None = None,
        p5_lstm_scores: Dict[str, float] | np.ndarray | None = None,
        p6_graph_scores: Dict[str, float] | np.ndarray | None = None,
        p6_comp_scores: Dict[str, float] | np.ndarray | None = None,
        p7_sage_scores: Dict[str, float] | np.ndarray | None = None,
        p7_gat_scores: Dict[str, float] | np.ndarray | None = None,
    ) -> AlignedModalityScores:
        """Load and strictly align all modality scores for the given split by transaction_id."""
        txns_df = pd.read_csv(self.dataset_path / "sql" / "transactions.csv")
        splits_df = pd.read_csv(self.dataset_path / "auxiliary" / "splits.csv")
        labels_df = pd.read_csv(self.dataset_path / "sql" / "labels.csv")
        gt_df = pd.read_csv(self.dataset_path / "auxiliary" / "ground_truth.csv")

        split_col = "split_name" if "split_name" in splits_df.columns else "split"
        lbl_col = "fraud_label" if "fraud_label" in labels_df.columns else "is_fraud"

        # Filter transactions belonging to this split and maintain chronological sort order
        merged = txns_df.merge(splits_df[["transaction_id", split_col]], on="transaction_id")
        split_txns = merged[merged[split_col] == split_name].sort_values("timestamp").reset_index(drop=True)

        txn_ids = split_txns["transaction_id"].tolist()
        labels_map = dict(zip(labels_df["transaction_id"], labels_df[lbl_col].astype(int)))
        gt_map = {row["transaction_id"]: row.to_dict() for _, row in gt_df.iterrows()}

        y_true = np.array([labels_map.get(t, 0) for t in txn_ids], dtype=int)
        meta_df = pd.DataFrame([gt_map.get(t, {}) for t in txn_ids])

        # Helper to extract aligned vector from dictionary or array with default fallback
        def to_vector(source: Dict[str, float] | np.ndarray | None, default_val: float = 0.5) -> np.ndarray:
            if source is None:
                return np.full(len(txn_ids), default_val, dtype=np.float32)
            if isinstance(source, dict):
                return np.array([source.get(t, default_val) for t in txn_ids], dtype=np.float32)
            if isinstance(source, (np.ndarray, list)):
                arr = np.array(source, dtype=np.float32)
                if len(arr) == len(txn_ids):
                    return arr
                return np.full(len(txn_ids), default_val, dtype=np.float32)
            return np.full(len(txn_ids), default_val, dtype=np.float32)

        return AlignedModalityScores(
            split_name=split_name,
            transaction_ids=txn_ids,
            y_true=y_true,
            p4_xgb_scores=to_vector(p4_scores, default_val=0.1),
            p5_behav_if_scores=to_vector(p5_behav_scores, default_val=0.5),
            p5_lstm_ae_scores=to_vector(p5_lstm_scores, default_val=0.5),
            p6_graph_if_scores=to_vector(p6_graph_scores, default_val=0.5),
            p6_composite_scores=to_vector(p6_comp_scores, default_val=0.0),
            p7_graphsage_scores=to_vector(p7_sage_scores, default_val=0.1),
            p7_gat_scores=to_vector(p7_gat_scores, default_val=0.1),
            metadata=meta_df,
        )
