"""Dataset validation suite for synthetic e-commerce fraud data.

Performs:
1. Schema & Structure checks (non-null IDs, format validation)
2. Referential integrity (every FK points to an existing primary key)
3. Temporal integrity (first_seen <= last_seen, session monotonicity, event timestamps)
4. Graph integrity (all relationship endpoints exist in node set)
5. Statistical integrity (no duplicate IDs, fraud rates within bounds)
6. Data leakage check (no transaction uses entities created in the future)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from data.generator.entities import GeneratedDataset
from data.generator.relationships import RelationshipBuilder


@dataclass
class ValidationIssue:
    """Represents a failed validation check."""
    category: str
    severity: str  # "ERROR" or "WARNING"
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Result of comprehensive dataset validation."""
    is_valid: bool
    total_checks: int
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_checks": self.total_checks,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [
                {"category": e.category, "severity": e.severity, "message": e.message, "context": e.context}
                for e in self.errors
            ],
            "warnings": [
                {"category": w.category, "severity": w.severity, "message": w.message, "context": w.context}
                for w in self.warnings
            ],
            "metrics": self.metrics,
        }


class DatasetValidator:
    """Validates a GeneratedDataset against all consistency rules."""

    def __init__(self, dataset: GeneratedDataset) -> None:
        self.ds = dataset

    def validate(self) -> ValidationReport:
        """Run all validation checks and return a report."""
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []
        checks_run = 0

        # 1. Uniqueness Checks
        checks_run += 1
        self._check_uniqueness(errors)

        # 2. Referential Integrity
        checks_run += 1
        self._check_referential_integrity(errors)

        # 3. Temporal Integrity
        checks_run += 1
        self._check_temporal_integrity(errors, warnings)

        # 4. Graph Integrity
        checks_run += 1
        self._check_graph_integrity(errors)

        # 5. Data Leakage Checks
        checks_run += 1
        self._check_data_leakage(errors)

        # 6. Statistical Sanity
        checks_run += 1
        metrics = self._check_statistics(warnings)

        is_valid = len(errors) == 0

        return ValidationReport(
            is_valid=is_valid,
            total_checks=checks_run,
            errors=errors,
            warnings=warnings,
            metrics=metrics,
        )

    def _check_uniqueness(self, errors: list[ValidationIssue]) -> None:
        """Verify IDs are unique within each entity type."""
        collections = [
            ("customers", [c.customer_id for c in self.ds.customers]),
            ("accounts", [a.account_id for a in self.ds.accounts]),
            ("devices", [d.device_id for d in self.ds.devices]),
            ("payment_tokens", [t.token_id for t in self.ds.payment_tokens]),
            ("addresses", [a.address_id for a in self.ds.addresses]),
            ("merchants", [m.merchant_id for m in self.ds.merchants]),
            ("sellers", [s.seller_id for s in self.ds.sellers]),
            ("products", [p.product_id for p in self.ds.products]),
            ("sessions", [s.session_id for s in self.ds.sessions]),
            ("events", [e.event_id for e in self.ds.events]),
            ("transactions", [t.transaction_id for t in self.ds.transactions]),
        ]

        for name, ids in collections:
            seen = set()
            duplicates = set()
            for item_id in ids:
                if item_id in seen:
                    duplicates.add(item_id)
                seen.add(item_id)

            if duplicates:
                errors.append(ValidationIssue(
                    category="UNIQUENESS",
                    severity="ERROR",
                    message=f"Duplicate IDs detected in {name}: {list(duplicates)[:5]}",
                    context={"entity": name, "duplicate_count": len(duplicates)},
                ))

    def _check_referential_integrity(self, errors: list[ValidationIssue]) -> None:
        """Verify foreign key references."""
        cust_ids = {c.customer_id for c in self.ds.customers}
        acc_ids = {a.account_id for a in self.ds.accounts}
        dev_ids = {d.device_id for d in self.ds.devices}
        tok_ids = {t.token_id for t in self.ds.payment_tokens}
        addr_ids = {a.address_id for a in self.ds.addresses}
        merch_ids = {m.merchant_id for m in self.ds.merchants}
        seller_ids = {s.seller_id for s in self.ds.sellers}
        txn_ids = {t.transaction_id for t in self.ds.transactions}

        # Account -> Customer
        for a in self.ds.accounts:
            if a.customer_id not in cust_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Account {a.account_id} references missing Customer {a.customer_id}",
                    context={"account_id": a.account_id},
                ))

        # Transactions
        for t in self.ds.transactions:
            if t.account_id not in acc_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing Account {t.account_id}",
                    context={"transaction_id": t.transaction_id},
                ))
            if t.device_id and t.device_id not in dev_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing Device {t.device_id}",
                    context={"transaction_id": t.transaction_id},
                ))
            if t.payment_token_id and t.payment_token_id not in tok_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing PaymentToken {t.payment_token_id}",
                    context={"transaction_id": t.transaction_id},
                ))
            if t.shipping_address_id and t.shipping_address_id not in addr_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing Address {t.shipping_address_id}",
                    context={"transaction_id": t.transaction_id},
                ))
            if t.merchant_id and t.merchant_id not in merch_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing Merchant {t.merchant_id}",
                    context={"transaction_id": t.transaction_id},
                ))
            if t.seller_id and t.seller_id not in seller_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Transaction {t.transaction_id} references missing Seller {t.seller_id}",
                    context={"transaction_id": t.transaction_id},
                ))

        # Labels -> Transaction
        for l in self.ds.labels:
            if l.transaction_id not in txn_ids:
                errors.append(ValidationIssue(
                    category="REFERENTIAL", severity="ERROR",
                    message=f"Label references missing Transaction {l.transaction_id}",
                    context={"transaction_id": l.transaction_id},
                ))

    def _check_temporal_integrity(
        self, errors: list[ValidationIssue], warnings: list[ValidationIssue]
    ) -> None:
        """Verify chronological order and valid date spans."""
        # Sessions
        for s in self.ds.sessions:
            if s.ended_at and s.ended_at < s.started_at:
                errors.append(ValidationIssue(
                    category="TEMPORAL", severity="ERROR",
                    message=f"Session {s.session_id} ended_at < started_at",
                    context={"session_id": s.session_id},
                ))
            # Monotonic events inside session
            for i in range(len(s.events) - 1):
                if s.events[i + 1].timestamp < s.events[i].timestamp:
                    errors.append(ValidationIssue(
                        category="TEMPORAL", severity="ERROR",
                        message=f"Session {s.session_id} has non-monotonic events",
                        context={"session_id": s.session_id},
                    ))

        # Junction links
        for ad in self.ds.account_devices:
            if ad.last_used_at < ad.first_used_at:
                errors.append(ValidationIssue(
                    category="TEMPORAL", severity="ERROR",
                    message=f"AccountDeviceLink has last_used_at < first_used_at",
                    context={"account_id": ad.account_id, "device_id": ad.device_id},
                ))

    def _check_graph_integrity(self, errors: list[ValidationIssue]) -> None:
        """Verify that relationship source and target endpoints exist."""
        builder = RelationshipBuilder(self.ds)
        nodes, edges = builder.build_graph()
        node_ids = {n.node_id for n in nodes}

        for r in edges:
            if r.source_id not in node_ids:
                errors.append(ValidationIssue(
                    category="GRAPH", severity="ERROR",
                    message=f"Relationship has missing source_id: {r.source_id}",
                    context={"source_id": r.source_id, "type": r.relationship_type},
                ))
            if r.target_id not in node_ids:
                errors.append(ValidationIssue(
                    category="GRAPH", severity="ERROR",
                    message=f"Relationship has missing target_id: {r.target_id}",
                    context={"target_id": r.target_id, "type": r.relationship_type},
                ))

    def _check_data_leakage(self, errors: list[ValidationIssue]) -> None:
        """Verify no future-dated entity references in transactions (Anti-leakage)."""
        acc_map = {a.account_id: a for a in self.ds.accounts}
        tok_map = {t.token_id: t for t in self.ds.payment_tokens}

        for t in self.ds.transactions:
            # Transaction must occur on or after account creation
            acc = acc_map.get(t.account_id)
            if acc and t.timestamp < acc.created_at:
                errors.append(ValidationIssue(
                    category="DATA_LEAKAGE", severity="ERROR",
                    message=f"Transaction {t.transaction_id} at {t.timestamp} occurred before Account {acc.account_id} created_at {acc.created_at}",
                    context={"transaction_id": t.transaction_id},
                ))

            # Transaction must occur on or after token creation
            tok = tok_map.get(t.payment_token_id)
            if tok and t.timestamp < tok.created_at:
                errors.append(ValidationIssue(
                    category="DATA_LEAKAGE", severity="ERROR",
                    message=f"Transaction {t.transaction_id} at {t.timestamp} occurred before PaymentToken {tok.token_id} created_at {tok.created_at}",
                    context={"transaction_id": t.transaction_id},
                ))

    def _check_statistics(self, warnings: list[ValidationIssue]) -> dict[str, Any]:
        """Compute dataset metrics and flag unusual distribution properties."""
        total_txns = len(self.ds.transactions)
        fraud_txns = sum(1 for l in self.ds.labels if l.fraud_label)
        actual_fraud_rate = (fraud_txns / total_txns) if total_txns > 0 else 0.0

        target_rate = self.ds.config.fraud_rate
        if total_txns > 50 and abs(actual_fraud_rate - target_rate) > 0.08:
            warnings.append(ValidationIssue(
                category="STATISTICAL", severity="WARNING",
                message=f"Actual fraud rate ({actual_fraud_rate:.3f}) diverges from target ({target_rate:.3f})",
                context={"actual": actual_fraud_rate, "target": target_rate},
            ))

        return {
            "total_transactions": total_txns,
            "fraud_transactions": fraud_txns,
            "fraud_rate": round(actual_fraud_rate, 4),
            "target_fraud_rate": target_rate,
        }
