"""Configuration parameters and deadline budgets for Real-Time Serving Architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class DeadlineBudgetConfig:
    """Per-stage deadline budget allocation (in milliseconds) with deadline propagation."""
    total_request_budget_ms: float = 45.0
    http_validation_ms: float = 2.0
    cache_lookup_ms: float = 5.0
    online_feature_extraction_ms: float = 7.0
    p4_transaction_model_ms: float = 5.0
    p5_behavioral_model_ms: float = 8.0
    p6_p7_graph_model_ms: float = 12.0
    fusion_and_rules_ms: float = 3.0
    response_serialization_ms: float = 3.0


@dataclass
class ServingConfig:
    """Master configuration for Phase 10 Real-Time Serving Service."""
    service_name: str = "fraud-intelligence-serving"
    service_version: str = "1.0.0"
    api_version: str = "v1"
    host: str = "0.0.0.0"
    port: int = 8000
    dataset_path: str = "data/datasets/dev_1k"
    models_dir: str = "models"
    output_dir: str = "models/phase10"
    idempotency_ttl_seconds: int = 3600  # 1 hour idempotency window
    enable_async_dossier: bool = True
    deadlines: DeadlineBudgetConfig = field(default_factory=DeadlineBudgetConfig)
