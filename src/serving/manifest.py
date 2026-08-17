"""Immutable model and service provenance manifest engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict

from src.serving.config import ServingConfig
from src.serving.schemas import ProvenanceManifest


class ProvenanceManifestEngine:
    """Generates deterministic SHA-256 fingerprint of the serving runtime."""

    def __init__(self, config: ServingConfig | None = None) -> None:
        self.config = config or ServingConfig()
        self.manifest = self._build_manifest()

    def _build_manifest(self) -> ProvenanceManifest:
        """Construct manifest and compute canonical SHA-256 hash."""
        versions = {
            "service_version": self.config.service_version,
            "p4_model_version": "v4.2-xgboost-calibrated",
            "p5_model_version": "v5.1-behav-iforest-lstm",
            "p6_model_version": "v6.0-graph-topological-if",
            "p7_model_version": "v7.0-hetero-graphsage",
            "fusion_version": "v8.0-hierarchical-meta-stacker",
            "rules_version": "v8.0-deterministic-policy",
            "router_version": "v8.0-dynamic-friction-router",
            "feature_registry_version": "v3.0-86-features",
        }

        # Canonical deterministic JSON string
        canonical_str = json.dumps(versions, sort_keys=True, separators=(",", ":"))
        prov_hash = hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()

        return ProvenanceManifest(
            **versions,
            provenance_hash=prov_hash,
        )

    def get_manifest(self) -> ProvenanceManifest:
        """Return cached immutable provenance manifest."""
        return self.manifest
