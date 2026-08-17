"""Ground-truth and label generator.

Generates:
1. SQL-compatible labels (sql/labels.csv) matching PostgreSQL table 'labels':
   - label_id (UUID or formatted ID)
   - transaction_id
   - fraud_label (bool)
   - label_source (label_source_type: synthetic_seed)

2. Auxiliary ground truth (auxiliary/ground_truth.csv) with research metadata:
   - transaction_id
   - fraud_label (bool)
   - fraud_pattern (str or None)
   - fraud_severity (str or None)
   - scenario_id (str or None)

Ensures every single transaction in the dataset has a corresponding label and ground truth record.
"""

from __future__ import annotations

from data.generator.entities import (
    FraudLabel,
    GeneratedDataset,
    GroundTruth,
    IdCounter,
)


class LabelGenerator:
    """Generates and reconciles labels for all transactions."""

    def __init__(self, dataset: GeneratedDataset, ids: IdCounter) -> None:
        self.ds = dataset
        self.ids = ids

    def generate_and_reconcile_labels(self) -> None:
        """Ensure all transactions have labels.

        Fraud transactions already received labels from FraudEngine.
        This method labels all remaining transactions as legitimate (fraud_label=False).
        """
        # Map existing labels and ground truth by transaction_id
        existing_label_txns = {l.transaction_id for l in self.ds.labels}
        existing_gt_txns = {gt.transaction_id for gt in self.ds.ground_truth}

        new_labels: list[FraudLabel] = []
        new_gt: list[GroundTruth] = []

        for txn in self.ds.transactions:
            if txn.transaction_id not in existing_label_txns:
                new_labels.append(FraudLabel(
                    transaction_id=txn.transaction_id,
                    fraud_label=False,
                    label_source="synthetic_seed",
                ))
            if txn.transaction_id not in existing_gt_txns:
                new_gt.append(GroundTruth(
                    transaction_id=txn.transaction_id,
                    fraud_pattern=None,
                    fraud_severity=None,
                    scenario_id=None,
                ))

        self.ds.labels.extend(new_labels)
        self.ds.ground_truth.extend(new_gt)
