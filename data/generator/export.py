"""Dataset exporter for SQL, graph, and auxiliary research datasets.

Exports:
- data/datasets/<dataset_name>/sql/ -> exact PostgreSQL schema matching tables
- data/datasets/<dataset_name>/graph/ -> Neo4j nodes and relationships CSVs
- data/datasets/<dataset_name>/auxiliary/ -> products, raw events, ground truth, split definitions
- data/datasets/<dataset_name>/dataset_summary.json -> comprehensive machine-readable report
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from data.generator.entities import GeneratedDataset
from data.generator.relationships import GraphNode, RelationshipBuilder


class DatasetExporter:
    """Exports generated dataset into structured files."""

    def __init__(self, dataset: GeneratedDataset, output_dir: str | Path | None = None) -> None:
        self.ds = dataset
        base_dir = Path(output_dir or dataset.config.output_dir)
        self.dataset_dir = base_dir / dataset.config.dataset_name
        self.sql_dir = self.dataset_dir / "sql"
        self.graph_dir = self.dataset_dir / "graph"
        self.aux_dir = self.dataset_dir / "auxiliary"

    def export_all(self, validation_report: dict[str, Any] | None = None) -> dict[str, Any]:
        """Export all CSVs, graph data, auxiliary files, and summary JSON."""
        self.sql_dir.mkdir(parents=True, exist_ok=True)
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.aux_dir.mkdir(parents=True, exist_ok=True)

        self._export_sql_tables()
        nodes, edges = self._export_graph()
        splits = self._export_auxiliary()

        summary = self._create_summary(nodes, edges, splits, validation_report)
        summary_path = self.dataset_dir / "dataset_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        return summary

    def _export_sql_tables(self) -> None:
        """Export all PostgreSQL matching tables."""
        # 1. customers.csv (customer_id, created_at, country, risk_flags)
        with open(self.sql_dir / "customers.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["customer_id", "created_at", "country", "risk_flags"])
            for c in self.ds.customers:
                writer.writerow([c.customer_id, c.created_at.isoformat(), c.country, json.dumps(c.risk_flags)])

        # 2. accounts.csv (account_id, customer_id, created_at, mfa_enabled, status)
        with open(self.sql_dir / "accounts.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["account_id", "customer_id", "created_at", "mfa_enabled", "status"])
            for a in self.ds.accounts:
                writer.writerow([a.account_id, a.customer_id, a.created_at.isoformat(), a.mfa_enabled, a.status])

        # 3. devices.csv (device_id, first_seen_at, device_fingerprint_hash, os, is_emulator_flag)
        with open(self.sql_dir / "devices.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["device_id", "first_seen_at", "device_fingerprint_hash", "os", "is_emulator_flag"])
            for d in self.ds.devices:
                writer.writerow([d.device_id, d.first_seen_at.isoformat(), d.device_fingerprint_hash, d.os, d.is_emulator_flag])

        # 4. account_devices.csv (account_id, device_id, first_used_at, last_used_at)
        with open(self.sql_dir / "account_devices.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["account_id", "device_id", "first_used_at", "last_used_at"])
            for ad in self.ds.account_devices:
                writer.writerow([ad.account_id, ad.device_id, ad.first_used_at.isoformat(), ad.last_used_at.isoformat()])

        # 5. payment_tokens.csv (token_id, token_type, created_at)
        with open(self.sql_dir / "payment_tokens.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["token_id", "token_type", "created_at"])
            for pt in self.ds.payment_tokens:
                writer.writerow([pt.token_id, pt.token_type, pt.created_at.isoformat()])

        # 6. account_payment_tokens.csv (account_id, token_id, first_used_at)
        with open(self.sql_dir / "account_payment_tokens.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["account_id", "token_id", "first_used_at"])
            for apt in self.ds.account_payment_tokens:
                writer.writerow([apt.account_id, apt.token_id, apt.first_used_at.isoformat()])

        # 7. addresses.csv (address_id, country, region_hash, is_freight_forwarder_flag)
        with open(self.sql_dir / "addresses.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["address_id", "country", "region_hash", "is_freight_forwarder_flag"])
            for addr in self.ds.addresses:
                writer.writerow([addr.address_id, addr.country, addr.region_hash, addr.is_freight_forwarder_flag])

        # 8. account_addresses.csv (account_id, address_id, address_type)
        with open(self.sql_dir / "account_addresses.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["account_id", "address_id", "address_type"])
            for aa in self.ds.account_addresses:
                writer.writerow([aa.account_id, aa.address_id, aa.address_type])

        # 9. merchants.csv (merchant_id, category, risk_tier)
        with open(self.sql_dir / "merchants.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["merchant_id", "category", "risk_tier"])
            for m in self.ds.merchants:
                writer.writerow([m.merchant_id, m.category, m.risk_tier])

        # 10. sellers.csv (seller_id, merchant_id, created_at)
        with open(self.sql_dir / "sellers.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["seller_id", "merchant_id", "created_at"])
            for s in self.ds.sellers:
                writer.writerow([s.seller_id, s.merchant_id, s.created_at.isoformat()])

        # 11. transactions.csv
        with open(self.sql_dir / "transactions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "transaction_id", "account_id", "device_id", "payment_token_id",
                "shipping_address_id", "merchant_id", "seller_id", "amount",
                "currency", "billing_country", "shipping_country", "ip_risk_score",
                "network_type", "timestamp", "status"
            ])
            for t in self.ds.transactions:
                writer.writerow([
                    t.transaction_id, t.account_id, t.device_id, t.payment_token_id,
                    t.shipping_address_id, t.merchant_id, t.seller_id, t.amount,
                    t.currency, t.billing_country, t.shipping_country, t.ip_risk_score,
                    t.network_type, t.timestamp.isoformat(), t.status
                ])

        # 12. sessions.csv
        with open(self.sql_dir / "sessions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["session_id", "account_id", "device_id", "ip_risk_score", "login_velocity", "started_at", "ended_at"])
            for s in self.ds.sessions:
                ended = s.ended_at.isoformat() if s.ended_at else ""
                writer.writerow([s.session_id, s.account_id, s.device_id, s.ip_risk_score, s.login_velocity, s.started_at.isoformat(), ended])

        # 13. labels.csv (label_id, transaction_id, fraud_label, label_source, labeled_at)
        with open(self.sql_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label_id", "transaction_id", "fraud_label", "label_source"])
            # Map transaction timestamps as labeled_at or generate sequential label_id
            for i, l in enumerate(self.ds.labels, 1):
                writer.writerow([f"LBL-{i:06d}", l.transaction_id, l.fraud_label, l.label_source])

    def _export_graph(self) -> tuple[list[GraphNode], list[Any]]:
        """Export Neo4j graph nodes and relationships."""
        builder = RelationshipBuilder(self.ds)
        nodes, edges = builder.build_graph()

        # nodes.csv
        with open(self.graph_dir / "nodes.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["node_id", "node_type", "properties"])
            for n in nodes:
                writer.writerow([n.node_id, n.node_type, json.dumps(n.properties)])

        # relationships.csv
        with open(self.graph_dir / "relationships.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "source_id", "source_type", "relationship_type",
                "target_id", "target_type", "first_seen", "last_seen", "event_count"
            ])
            for r in edges:
                writer.writerow([
                    r.source_id, r.source_type, r.relationship_type,
                    r.target_id, r.target_type, r.first_seen.isoformat(),
                    r.last_seen.isoformat(), r.event_count
                ])

        return nodes, edges

    def _export_auxiliary(self) -> dict[str, int]:
        """Export research/auxiliary files."""
        # 1. products.csv
        with open(self.aux_dir / "products.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["product_id", "merchant_id", "category", "base_price", "price_variance"])
            for p in self.ds.products:
                writer.writerow([p.product_id, p.merchant_id, p.category, p.base_price, p.price_variance])

        # 2. events.csv
        with open(self.aux_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["event_id", "event_type", "timestamp", "session_id", "account_id", "device_id", "metadata"])
            for e in self.ds.events:
                writer.writerow([e.event_id, e.event_type, e.timestamp.isoformat(), e.session_id, e.account_id, e.device_id, json.dumps(e.metadata)])

        # 3. ground_truth.csv
        with open(self.aux_dir / "ground_truth.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["transaction_id", "fraud_pattern", "fraud_severity", "scenario_id"])
            for gt in self.ds.ground_truth:
                writer.writerow([gt.transaction_id, gt.fraud_pattern or "", gt.fraud_severity or "", gt.scenario_id or ""])

        # 4. splits.csv (chronological timeline partitioning)
        splits_count = self._export_splits()
        return splits_count

    def _export_splits(self) -> dict[str, int]:
        """Partition transactions into train, validation, test, and drift_test splits chronologically."""
        if not self.ds.transactions:
            return {"train": 0, "validation": 0, "test": 0, "drift_test": 0}

        sim_start = datetime.fromisoformat(self.ds.config.start_date).replace(tzinfo=timezone.utc)
        sim_duration = timedelta(days=self.ds.config.simulation_days)

        train_cutoff = sim_start + sim_duration * self.ds.config.train_ratio
        val_cutoff = train_cutoff + sim_duration * self.ds.config.validation_ratio
        test_cutoff = val_cutoff + sim_duration * self.ds.config.test_ratio

        split_counts = {"train": 0, "validation": 0, "test": 0, "drift_test": 0}

        with open(self.aux_dir / "splits.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["transaction_id", "timestamp", "split_name"])
            for t in self.ds.transactions:
                if t.timestamp < train_cutoff:
                    s_name = "train"
                elif t.timestamp < val_cutoff:
                    s_name = "validation"
                elif t.timestamp < test_cutoff:
                    s_name = "test"
                else:
                    s_name = "drift_test"
                writer.writerow([t.transaction_id, t.timestamp.isoformat(), s_name])
                split_counts[s_name] += 1

        return split_counts

    def _create_summary(
        self,
        nodes: list[GraphNode],
        edges: list[Any],
        splits: dict[str, int],
        validation_report: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Generate comprehensive summary object."""
        # Fraud breakdown by scenario
        fraud_by_scenario: dict[str, int] = {}
        for gt in self.ds.ground_truth:
            if gt.fraud_pattern:
                fraud_by_scenario[gt.fraud_pattern] = fraud_by_scenario.get(gt.fraud_pattern, 0) + 1

        total_txns = len(self.ds.transactions)
        fraud_txns = sum(1 for l in self.ds.labels if l.fraud_label)
        actual_fraud_rate = (fraud_txns / total_txns) if total_txns > 0 else 0.0

        ts_min = self.ds.transactions[0].timestamp.isoformat() if self.ds.transactions else None
        ts_max = self.ds.transactions[-1].timestamp.isoformat() if self.ds.transactions else None

        return {
            "dataset_name": self.ds.config.dataset_name,
            "seed": self.ds.config.random_seed,
            "simulation_days": self.ds.config.simulation_days,
            "timestamp_range": {
                "start": ts_min,
                "end": ts_max,
            },
            "entity_counts": {
                "customers": len(self.ds.customers),
                "accounts": len(self.ds.accounts),
                "devices": len(self.ds.devices),
                "networks": len(self.ds.networks),
                "payment_tokens": len(self.ds.payment_tokens),
                "addresses": len(self.ds.addresses),
                "merchants": len(self.ds.merchants),
                "sellers": len(self.ds.sellers),
                "products": len(self.ds.products),
            },
            "behavioral_counts": {
                "sessions": len(self.ds.sessions),
                "events": len(self.ds.events),
                "transactions": total_txns,
            },
            "graph_counts": {
                "nodes": len(nodes),
                "relationships": len(edges),
            },
            "fraud_distribution": {
                "total_fraud_transactions": fraud_txns,
                "actual_fraud_rate": round(actual_fraud_rate, 4),
                "target_fraud_rate": self.ds.config.fraud_rate,
                "by_scenario": fraud_by_scenario,
            },
            "chronological_splits": splits,
            "validation": validation_report or {"status": "unvalidated"},
        }
