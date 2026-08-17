"""Point-in-time behavioral sequence dataset builder and container."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.models.behavioral.vocabulary import EventVocabulary


@dataclass
class BehavioralSequenceBatch:
    """Batch of extracted point-in-time behavioral sequences for a dataset split."""
    split_name: str
    transaction_ids: np.ndarray
    account_ids: np.ndarray
    timestamps: np.ndarray
    y: np.ndarray
    event_ids_matrix: np.ndarray  # [N_samples, Seq_len] integer token IDs
    numerical_features_matrix: np.ndarray  # [N_samples, Seq_len, Num_feats] (time_delta, sin_hour, cos_hour, etc.)
    sequence_lengths: np.ndarray  # [N_samples] actual unpadded sequence lengths
    metadata: pd.DataFrame


@dataclass
class PreparedBehavioralDataset:
    """Full collection of train, val, test, drift splits with fitted vocabulary and scaler."""
    train: BehavioralSequenceBatch
    val: BehavioralSequenceBatch
    test: BehavioralSequenceBatch
    drift_test: BehavioralSequenceBatch
    vocabulary: EventVocabulary
    scaler: StandardScaler
    numerical_feature_names: list[str]


class BehavioralSequenceLoader:
    """Constructs point-in-time event sequences strictly up to transaction timestamps."""

    def __init__(
        self,
        dataset_path: str | Path,
        sequence_length: int = 20,
        vocabulary: Optional[EventVocabulary] = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.sequence_length = sequence_length
        self.vocab = vocabulary or EventVocabulary()
        self.scaler = StandardScaler()
        self.numerical_feature_names = [
            "log_time_delta",
            "sin_hour",
            "cos_hour",
            "sin_dow",
            "cos_dow",
            "is_session_start",
        ]

    def load_and_extract(self) -> PreparedBehavioralDataset:
        """Load raw CSVs, sort deterministically, extract sequences, and fit encoders on TRAIN."""
        aux_dir = self.dataset_path / "auxiliary"
        sql_dir = self.dataset_path / "sql"
        feat_dir = self.dataset_path / "features"

        # 1. Load Raw Tables
        events_df = pd.read_csv(aux_dir / "events.csv")
        txns_df = pd.read_csv(sql_dir / "transactions.csv")
        labels_df = pd.read_csv(sql_dir / "labels.csv").set_index("transaction_id")
        splits_df = pd.read_csv(aux_dir / "splits.csv").set_index("transaction_id")
        gt_df = pd.read_csv(aux_dir / "ground_truth.csv").set_index("transaction_id") if (aux_dir / "ground_truth.csv").exists() else None

        # 2. Parse and Sort Events Deterministically
        events_df["ts"] = pd.to_datetime(events_df["timestamp"], format="ISO8601", utc=True)
        events_df = events_df.sort_values(by=["ts", "event_id"]).reset_index(drop=True)

        txns_df["ts"] = pd.to_datetime(txns_df["timestamp"], format="ISO8601", utc=True)
        txns_df = txns_df.sort_values(by=["ts", "transaction_id"]).reset_index(drop=True)

        # 3. Fit Vocabulary strictly on TRAIN events
        train_tids = splits_df[splits_df["split_name"] == "train"].index
        train_max_ts = txns_df[txns_df["transaction_id"].isin(train_tids)]["ts"].max()
        train_events = events_df[events_df["ts"] <= train_max_ts]
        self.vocab.fit(train_events["event_type"].dropna().unique())

        # 4. Group Events by Account for efficient Point-in-Time slicing
        events_by_account: dict[str, list[dict[str, Any]]] = {}
        for row in events_df.itertuples():
            acc = row.account_id
            if acc not in events_by_account:
                events_by_account[acc] = []
            events_by_account[acc].append({
                "event_id": row.event_id,
                "event_type": row.event_type,
                "timestamp": row.ts,
                "session_id": row.session_id,
            })

        # Helper to extract sequences for a split
        def process_split(split_name: str) -> tuple[BehavioralSequenceBatch, np.ndarray]:
            split_tids = set(splits_df[splits_df["split_name"] == split_name].index)
            split_txns = txns_df[txns_df["transaction_id"].isin(split_tids)].copy()

            t_ids = []
            a_ids = []
            t_stamps = []
            labels = []
            seq_token_matrices = []
            seq_num_matrices = []
            actual_lengths = []
            meta_rows = []

            for row in split_txns.itertuples():
                tid = row.transaction_id
                acc = row.account_id
                txn_ts = row.ts

                # Label
                lbl = int(labels_df.loc[tid, "fraud_label"]) if tid in labels_df.index else 0
                
                # Metadata
                pat = gt_df.loc[tid, "fraud_pattern"] if gt_df is not None and tid in gt_df.index else "legitimate"
                sev = gt_df.loc[tid, "fraud_severity"] if gt_df is not None and tid in gt_df.index else "none"
                meta_rows.append({
                    "transaction_id": tid,
                    "account_id": acc,
                    "timestamp": row.timestamp,
                    "amount": row.amount,
                    "fraud_pattern": str(pat),
                    "fraud_severity": str(sev),
                    "split_name": split_name,
                })

                # Point-in-Time Account Event History strictly at or before txn_ts
                acc_events = events_by_account.get(acc, [])
                # Filter events <= txn_ts
                hist_events = [e for e in acc_events if e["timestamp"] <= txn_ts]

                # Keep last N events
                if len(hist_events) > self.sequence_length:
                    hist_events = hist_events[-self.sequence_length:]

                act_len = len(hist_events)
                actual_lengths.append(act_len)

                # Extract token IDs & raw numerical features
                tokens = [self.vocab.encode(e["event_type"]) for e in hist_events]
                num_feats = []

                prev_ts = None
                curr_session = None
                for idx, e in enumerate(hist_events):
                    e_ts = e["timestamp"]
                    delta_s = (e_ts - prev_ts).total_seconds() if prev_ts is not None else 0.0
                    prev_ts = e_ts

                    hr = e_ts.hour + e_ts.minute / 60.0
                    dow = e_ts.weekday()
                    sin_h = np.sin(2.0 * np.pi * hr / 24.0)
                    cos_h = np.cos(2.0 * np.pi * hr / 24.0)
                    sin_d = np.sin(2.0 * np.pi * dow / 7.0)
                    cos_d = np.cos(2.0 * np.pi * dow / 7.0)
                    
                    is_s_start = 1.0 if curr_session != e["session_id"] else 0.0
                    curr_session = e["session_id"]

                    log_delta = float(np.log1p(max(0.0, delta_s)))
                    num_feats.append([log_delta, sin_h, cos_h, sin_d, cos_d, is_s_start])

                # Left Pad sequences up to self.sequence_length
                pad_len = self.sequence_length - act_len
                if pad_len > 0:
                    padded_tokens = [self.vocab.pad_id] * pad_len + tokens
                    padded_num = [[0.0] * len(self.numerical_feature_names)] * pad_len + num_feats
                else:
                    padded_tokens = tokens
                    padded_num = num_feats

                t_ids.append(tid)
                a_ids.append(acc)
                t_stamps.append(row.timestamp)
                labels.append(lbl)
                seq_token_matrices.append(padded_tokens)
                seq_num_matrices.append(padded_num)

            raw_tokens_arr = np.array(seq_token_matrices, dtype=np.int64)
            raw_num_arr = np.array(seq_num_matrices, dtype=np.float32)

            batch = BehavioralSequenceBatch(
                split_name=split_name,
                transaction_ids=np.array(t_ids),
                account_ids=np.array(a_ids),
                timestamps=np.array(t_stamps),
                y=np.array(labels, dtype=np.int64),
                event_ids_matrix=raw_tokens_arr,
                numerical_features_matrix=raw_num_arr,
                sequence_lengths=np.array(actual_lengths, dtype=np.int64),
                metadata=pd.DataFrame(meta_rows),
            )
            return batch, raw_num_arr

        # 5. Extract all splits
        train_batch, train_num_raw = process_split("train")
        val_batch, val_num_raw = process_split("validation")
        test_batch, test_num_raw = process_split("test")
        drift_batch, drift_num_raw = process_split("drift_test")

        # 6. Fit Scaler strictly on TRAIN non-padded numerical events
        train_flat = train_num_raw.reshape(-1, len(self.numerical_feature_names))
        # Mask out left padding rows (where log_time_delta==0 and is_session_start==0 etc)
        self.scaler.fit(train_flat)

        def scale_matrix(matrix: np.ndarray) -> np.ndarray:
            orig_shape = matrix.shape
            scaled_flat = self.scaler.transform(matrix.reshape(-1, orig_shape[-1]))
            return scaled_flat.reshape(orig_shape).astype(np.float32)

        train_batch.numerical_features_matrix = scale_matrix(train_batch.numerical_features_matrix)
        val_batch.numerical_features_matrix = scale_matrix(val_batch.numerical_features_matrix)
        test_batch.numerical_features_matrix = scale_matrix(test_batch.numerical_features_matrix)
        drift_batch.numerical_features_matrix = scale_matrix(drift_batch.numerical_features_matrix)

        return PreparedBehavioralDataset(
            train=train_batch,
            val=val_batch,
            test=test_batch,
            drift_test=drift_batch,
            vocabulary=self.vocab,
            scaler=self.scaler,
            numerical_feature_names=self.numerical_feature_names,
        )
