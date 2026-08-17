"""Pydantic schemas for real-time fraud scoring API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TransactionPayload(BaseModel):
    """Core transaction payload for scoring."""
    transaction_id: str = Field(..., description="Unique transaction identifier")
    account_id: str = Field(..., description="Customer account ID")
    amount: float = Field(..., gt=0.0, description="Transaction monetary amount")
    currency: str = Field(default="USD", description="ISO currency code")
    timestamp: str = Field(..., description="Transaction ISO8601 timestamp")
    merchant_id: str = Field(default="MERCH-001", description="Merchant identifier")
    device_id: str = Field(default="DEV-001", description="Device hardware identifier")
    payment_token: str = Field(default="PT-001", description="Tokenized payment instrument")
    shipping_address_id: str = Field(default="ADDR-001", description="Shipping destination address ID")
    billing_address_id: str = Field(default="ADDR-001", description="Billing address ID")
    ip_address: Optional[str] = Field(default="192.168.1.1", description="Client IP address")
    # Contextual flags
    is_emulator: bool = Field(default=False, description="Device emulation telemetry flag")
    is_freight_forwarder: bool = Field(default=False, description="Freight forwarder address flag")
    session_id: Optional[str] = Field(default=None, description="Active user session ID")


class ScoreRequest(BaseModel):
    """Real-time transaction scoring request with idempotency support."""
    transaction: TransactionPayload
    request_id: Optional[str] = Field(default=None, description="Unique client request ID")
    idempotency_key: Optional[str] = Field(default=None, description="Idempotency deduplication key")


class ModalityScoreDetail(BaseModel):
    """Individual modality score breakdown."""
    modality_name: str
    calibrated_probability: float
    status: str = Field(default="AVAILABLE", description="AVAILABLE, TIMEOUT, or FAILED")


class ProvenanceManifest(BaseModel):
    """Immutable model and pipeline provenance fingerprint."""
    service_version: str
    p4_model_version: str
    p5_model_version: str
    p6_model_version: str
    p7_model_version: str
    fusion_version: str
    rules_version: str
    router_version: str
    feature_registry_version: str
    provenance_hash: str


class LatencyBreakdown(BaseModel):
    """Measured latency per processing stage in milliseconds."""
    cache_lookup_ms: float
    online_feature_extraction_ms: float
    model_inference_ms: float
    fusion_and_rules_ms: float
    total_latency_ms: float


class ScoreResponse(BaseModel):
    """Synchronous real-time risk assessment response."""
    transaction_id: str
    account_id: str
    risk_score: float = Field(..., ge=0.0, le=1000.0, description="Unified risk score R in [0, 1000]")
    decision_action: str = Field(..., description="ALLOW, STEP_UP_2FA, MANUAL_REVIEW, or DECLINE")
    is_hard_override: bool = Field(default=False, description="Whether deterministic hard rule overrode stacker")
    signal_status: str = Field(..., description="FULL, PARTIAL_BEHAVIOR, PARTIAL_GRAPH, TRANSACTION_ONLY, or CRITICAL_FAILURE")
    available_modalities: List[str]
    unavailable_modalities: List[str]
    degradation_policy: str
    reason_codes: List[str]
    modality_probabilities: Dict[str, float]
    provenance_manifest: ProvenanceManifest
    latency_breakdown: LatencyBreakdown
    is_idempotent_replay: bool = Field(default=False, description="True if response returned from idempotent cache")


class ExplainRequest(BaseModel):
    """Investigation dossier request for a historical or live transaction."""
    transaction_id: str = Field(..., description="Transaction ID to explain")
    assessment_reference: Optional[str] = Field(default=None, description="Optional immutable assessment hash")


class ExplainResponse(BaseModel):
    """Full investigation explanation containing reason codes, TreeSHAP, and narrative."""
    transaction_id: str
    account_id: str
    risk_score: float
    decision_action: str
    analyst_narrative: str
    reason_codes: List[Dict[str, Any]]
    modality_influences: List[Dict[str, Any]]
    top_transaction_features: List[Dict[str, Any]]
    graph_summary: Dict[str, Any]
    provenance_hash: str
    is_point_in_time_valid: bool


class HealthResponse(BaseModel):
    """Service health and readiness response."""
    status: str = "HEALTHY"
    service_name: str
    service_version: str
    models_loaded: bool
    cache_ready: bool
    provenance_hash: str
    uptime_seconds: float
