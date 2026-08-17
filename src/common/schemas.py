"""Pydantic models for event ingestion and risk-score responses.

These schemas define the contract between the API layer, the scoring
pipeline, and external consumers. They match the event schema in §9
of the system design.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RiskCategory(str, Enum):
    """Risk classification bucket for a scored transaction."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class NetworkType(str, Enum):
    """Observed network type for the originating connection."""
    RESIDENTIAL = "residential"
    DATACENTER = "datacenter"
    VPN = "vpn"
    MOBILE = "mobile"
    UNKNOWN = "unknown"


class EventType(str, Enum):
    """Supported event types in the ingestion pipeline."""
    TRANSACTION = "transaction"
    LOGIN = "login"
    DEVICE_CHANGE = "device_change"
    PAYMENT_METHOD_CHANGE = "payment_method_change"


class LabelSource(str, Enum):
    """Provenance of a fraud label — must match label_source_type in SQL."""
    ANALYST = "analyst"
    CHARGEBACK = "chargeback"
    SYNTHETIC_SEED = "synthetic_seed"
    RULE_AUTO = "rule_auto"
    MODEL_AUTO = "model_auto"


# ---------------------------------------------------------------------------
# Event sub-models (§9)
# ---------------------------------------------------------------------------

class TransactionPayload(BaseModel):
    """Transaction-specific fields within an event."""
    transaction_id: str
    amount: Decimal = Field(ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    merchant_id: str
    seller_id: Optional[str] = None
    payment_token_id: str
    shipping_address_id: Optional[str] = None
    billing_country: Optional[str] = Field(default=None, min_length=2, max_length=3)
    shipping_country: Optional[str] = Field(default=None, min_length=2, max_length=3)


class NetworkInfo(BaseModel):
    """Network/IP metadata attached to an event."""
    ip_risk_score: float = Field(ge=0.0, le=1.0)
    network_type: NetworkType = NetworkType.UNKNOWN
    asn_category: Optional[str] = None


class EventEnvelope(BaseModel):
    """Top-level event envelope for the ingestion API.

    Every event — regardless of type — is wrapped in this envelope.
    The ``transaction`` field is present only for transaction events.
    """
    event_id: str
    event_type: EventType
    timestamp: datetime
    account_id: str
    device_id: str
    session_id: Optional[str] = None
    transaction: Optional[TransactionPayload] = None
    network: NetworkInfo
    schema_version: str = Field(default="1.0")

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, v: str) -> str:
        if v != "1.0":
            raise ValueError(f"Unsupported schema version: {v}. Expected '1.0'.")
        return v


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class RiskScoreBreakdown(BaseModel):
    """Per-signal score breakdown returned with every scoring decision."""
    ml_score: Optional[float] = Field(default=None, ge=0, le=100)
    behavioral_score: Optional[float] = Field(default=None, ge=0, le=100)
    graph_score: Optional[float] = Field(default=None, ge=0, le=100)
    rule_score: Optional[float] = Field(default=None, ge=0, le=100)


class RiskScoreResponse(BaseModel):
    """Full risk-scoring response for a single transaction."""
    transaction_id: str
    fused_score: float = Field(ge=0, le=100)
    risk_category: RiskCategory
    breakdown: RiskScoreBreakdown
    explanation: list[str] = Field(
        default_factory=list,
        description="Human-readable reasons for non-LOW decisions.",
    )
    model_version: str
    computed_at: datetime


class HealthResponse(BaseModel):
    """Response schema for the /health endpoint."""
    status: str = "ok"
    version: str
    api_version: str
