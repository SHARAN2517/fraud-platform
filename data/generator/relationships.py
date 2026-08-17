"""Graph relationship builder for the entity graph.

Extracts graph nodes and edges from the generated dataset matching
the Neo4j schema defined in scripts/neo4j/001_constraints.cypher.

Nodes:
- Customer (customer_id, country, created_at)
- Account (account_id, customer_id, status, mfa_enabled, created_at)
- Device (device_id, device_fingerprint_hash, os, is_emulator)
- PaymentToken (token_id, token_type, created_at)
- Address (address_id, country, region_hash, is_freight_forwarder)
- Merchant (merchant_id, category, risk_tier)
- Seller (seller_id, merchant_id, created_at)
- Transaction (transaction_id, amount, currency, timestamp, status)
- IPNetwork (network_id, network_type, country, asn_category, base_ip_risk_score)

Relationships (with first_seen, last_seen, event_count):
- (Customer)-[:HAS_ACCOUNT]->(Account)
- (Account)-[:USED_DEVICE]->(Device)
- (Account)-[:USES_TOKEN]->(PaymentToken)
- (Account)-[:ASSOCIATED_ADDRESS]->(Address)
- (Account)-[:PERFORMED_TRANSACTION]->(Transaction)
- (Transaction)-[:USED_DEVICE]->(Device)
- (Transaction)-[:PAID_WITH]->(PaymentToken)
- (Transaction)-[:SHIPPED_TO]->(Address)
- (Transaction)-[:PROCESSED_BY]->(Merchant)
- (Transaction)-[:FULFILLED_BY]->(Seller)
- (Transaction)-[:ORIGINATED_FROM_IP]->(IPNetwork)
- (Merchant)-[:HAS_SELLER]->(Seller)
- (Account)-[:SHARED_DEVICE]->(Account)  (from ring/mule scenarios)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from data.generator.entities import (
    EntityRelationship,
    GeneratedDataset,
)


@dataclass
class GraphNode:
    """Represents a node in the graph export."""
    node_id: str
    node_type: str
    properties: dict


class RelationshipBuilder:
    """Constructs nodes and relationships from a GeneratedDataset."""

    def __init__(self, dataset: GeneratedDataset) -> None:
        self.ds = dataset

    def build_graph(self) -> tuple[list[GraphNode], list[EntityRelationship]]:
        """Extract all graph nodes and deduplicated relationships.

        Returns (nodes, relationships) and updates dataset.relationships.
        """
        nodes: list[GraphNode] = []
        relationships: list[EntityRelationship] = []

        # 1. Build Nodes
        # Customer
        for c in self.ds.customers:
            nodes.append(GraphNode(
                node_id=c.customer_id,
                node_type="Customer",
                properties={
                    "country": c.country,
                    "created_at": c.created_at.isoformat(),
                    "segment": c.segment.value,
                },
            ))

        # Account
        for a in self.ds.accounts:
            nodes.append(GraphNode(
                node_id=a.account_id,
                node_type="Account",
                properties={
                    "customer_id": a.customer_id,
                    "status": a.status,
                    "mfa_enabled": a.mfa_enabled,
                    "created_at": a.created_at.isoformat(),
                },
            ))

        # Device
        for d in self.ds.devices:
            nodes.append(GraphNode(
                node_id=d.device_id,
                node_type="Device",
                properties={
                    "device_fingerprint_hash": d.device_fingerprint_hash,
                    "os": d.os,
                    "is_emulator": d.is_emulator_flag,
                    "first_seen_at": d.first_seen_at.isoformat(),
                },
            ))

        # PaymentToken
        for t in self.ds.payment_tokens:
            nodes.append(GraphNode(
                node_id=t.token_id,
                node_type="PaymentToken",
                properties={
                    "token_type": t.token_type,
                    "created_at": t.created_at.isoformat(),
                },
            ))

        # Address
        for a in self.ds.addresses:
            nodes.append(GraphNode(
                node_id=a.address_id,
                node_type="Address",
                properties={
                    "country": a.country,
                    "region_hash": a.region_hash,
                    "is_freight_forwarder": a.is_freight_forwarder_flag,
                },
            ))

        # Merchant
        for m in self.ds.merchants:
            nodes.append(GraphNode(
                node_id=m.merchant_id,
                node_type="Merchant",
                properties={
                    "category": m.category,
                    "risk_tier": m.risk_tier,
                },
            ))

        # Seller
        for s in self.ds.sellers:
            nodes.append(GraphNode(
                node_id=s.seller_id,
                node_type="Seller",
                properties={
                    "merchant_id": s.merchant_id,
                    "created_at": s.created_at.isoformat(),
                },
            ))

        # IPNetwork
        for n in self.ds.networks:
            nodes.append(GraphNode(
                node_id=n.network_id,
                node_type="IPNetwork",
                properties={
                    "network_type": n.network_type,
                    "country": n.country,
                    "asn_category": n.asn_category,
                    "base_ip_risk_score": n.base_ip_risk_score,
                },
            ))

        # Transaction
        for t in self.ds.transactions:
            nodes.append(GraphNode(
                node_id=t.transaction_id,
                node_type="Transaction",
                properties={
                    "amount": t.amount,
                    "currency": t.currency,
                    "timestamp": t.timestamp.isoformat(),
                    "status": t.status,
                    "network_type": t.network_type,
                },
            ))

        # 2. Build Relationships
        # Customer -> Account
        for a in self.ds.accounts:
            relationships.append(EntityRelationship(
                source_id=a.customer_id,
                source_type="Customer",
                relationship_type="HAS_ACCOUNT",
                target_id=a.account_id,
                target_type="Account",
                first_seen=a.created_at,
                last_seen=a.created_at,
                event_count=1,
            ))

        # Account -> Device (from junction)
        for ad in self.ds.account_devices:
            relationships.append(EntityRelationship(
                source_id=ad.account_id,
                source_type="Account",
                relationship_type="USED_DEVICE",
                target_id=ad.device_id,
                target_type="Device",
                first_seen=ad.first_used_at,
                last_seen=ad.last_used_at,
                event_count=1,
            ))

        # Account -> PaymentToken (from junction)
        for at in self.ds.account_payment_tokens:
            relationships.append(EntityRelationship(
                source_id=at.account_id,
                source_type="Account",
                relationship_type="USES_TOKEN",
                target_id=at.token_id,
                target_type="PaymentToken",
                first_seen=at.first_used_at,
                last_seen=at.first_used_at,
                event_count=1,
            ))

        # Account -> Address (from junction)
        for aa in self.ds.account_addresses:
            relationships.append(EntityRelationship(
                source_id=aa.account_id,
                source_type="Account",
                relationship_type="ASSOCIATED_ADDRESS",
                target_id=aa.address_id,
                target_type="Address",
                first_seen=datetime.fromisoformat(self.ds.config.start_date),
                last_seen=datetime.fromisoformat(self.ds.config.start_date),
                event_count=1,
            ))

        # Merchant -> Seller
        for s in self.ds.sellers:
            relationships.append(EntityRelationship(
                source_id=s.merchant_id,
                source_type="Merchant",
                relationship_type="HAS_SELLER",
                target_id=s.seller_id,
                target_type="Seller",
                first_seen=s.created_at,
                last_seen=s.created_at,
                event_count=1,
            ))

        # Transaction relationships
        for txn in self.ds.transactions:
            # Account -> Transaction
            relationships.append(EntityRelationship(
                source_id=txn.account_id,
                source_type="Account",
                relationship_type="PERFORMED_TRANSACTION",
                target_id=txn.transaction_id,
                target_type="Transaction",
                first_seen=txn.timestamp,
                last_seen=txn.timestamp,
                event_count=1,
            ))
            # Transaction -> Device
            if txn.device_id:
                relationships.append(EntityRelationship(
                    source_id=txn.transaction_id,
                    source_type="Transaction",
                    relationship_type="USED_DEVICE",
                    target_id=txn.device_id,
                    target_type="Device",
                    first_seen=txn.timestamp,
                    last_seen=txn.timestamp,
                    event_count=1,
                ))
            # Transaction -> PaymentToken
            if txn.payment_token_id:
                relationships.append(EntityRelationship(
                    source_id=txn.transaction_id,
                    source_type="Transaction",
                    relationship_type="PAID_WITH",
                    target_id=txn.payment_token_id,
                    target_type="PaymentToken",
                    first_seen=txn.timestamp,
                    last_seen=txn.timestamp,
                    event_count=1,
                ))
            # Transaction -> Address
            if txn.shipping_address_id:
                relationships.append(EntityRelationship(
                    source_id=txn.transaction_id,
                    source_type="Transaction",
                    relationship_type="SHIPPED_TO",
                    target_id=txn.shipping_address_id,
                    target_type="Address",
                    first_seen=txn.timestamp,
                    last_seen=txn.timestamp,
                    event_count=1,
                ))
            # Transaction -> Merchant
            if txn.merchant_id:
                relationships.append(EntityRelationship(
                    source_id=txn.transaction_id,
                    source_type="Transaction",
                    relationship_type="PROCESSED_BY",
                    target_id=txn.merchant_id,
                    target_type="Merchant",
                    first_seen=txn.timestamp,
                    last_seen=txn.timestamp,
                    event_count=1,
                ))
            # Transaction -> Seller
            if txn.seller_id:
                relationships.append(EntityRelationship(
                    source_id=txn.transaction_id,
                    source_type="Transaction",
                    relationship_type="FULFILLED_BY",
                    target_id=txn.seller_id,
                    target_type="Seller",
                    first_seen=txn.timestamp,
                    last_seen=txn.timestamp,
                    event_count=1,
                ))

        # Include any custom scenario relationships already generated
        relationships.extend(self.ds.relationships)

        # Deduplicate and aggregate edge event_count, first_seen, last_seen
        deduped = self._deduplicate_relationships(relationships)
        self.ds.relationships = deduped

        return nodes, deduped

    def _deduplicate_relationships(
        self, raw: list[EntityRelationship]
    ) -> list[EntityRelationship]:
        """Merge multiple instances of (source, rel, target) into a single edge with aggregated counts."""
        edge_map: dict[tuple[str, str, str], EntityRelationship] = {}

        for r in raw:
            key = (r.source_id, r.relationship_type, r.target_id)
            if key not in edge_map:
                edge_map[key] = EntityRelationship(
                    source_id=r.source_id,
                    source_type=r.source_type,
                    relationship_type=r.relationship_type,
                    target_id=r.target_id,
                    target_type=r.target_type,
                    first_seen=r.first_seen,
                    last_seen=r.last_seen,
                    event_count=r.event_count,
                )
            else:
                existing = edge_map[key]
                existing.first_seen = min(existing.first_seen, r.first_seen)
                existing.last_seen = max(existing.last_seen, r.last_seen)
                existing.event_count += r.event_count

        return list(edge_map.values())
