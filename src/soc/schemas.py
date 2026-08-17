"""Pydantic models and schemas for SOC case management and analyst workflows."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UserRole(str, Enum):
    """Role-based access control roles."""
    ANALYST = "ANALYST"
    SENIOR_ANALYST = "SENIOR_ANALYST"
    INVESTIGATOR = "INVESTIGATOR"
    SOC_MANAGER = "SOC_MANAGER"
    ML_OPERATOR = "ML_OPERATOR"


class CaseStatus(str, Enum):
    """Case lifecycle state machine states."""
    QUEUED = "QUEUED"
    ASSIGNED = "ASSIGNED"
    INVESTIGATING = "INVESTIGATING"
    PENDING_INFORMATION = "PENDING_INFORMATION"
    ESCALATED = "ESCALATED"
    RESOLVED_CONFIRMED_FRAUD = "RESOLVED_CONFIRMED_FRAUD"
    RESOLVED_FALSE_POSITIVE = "RESOLVED_FALSE_POSITIVE"
    RESOLVED_BENIGN_SHARED_ENTITY = "RESOLVED_BENIGN_SHARED_ENTITY"
    RESOLVED_ESCALATED = "RESOLVED_ESCALATED"
    CANCELLED = "CANCELLED"


class CasePriority(str, Enum):
    """Case SLA priority categories."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ImmutableEvidenceSnapshot(BaseModel):
    """Point-in-time evidence snapshot recorded at transaction scoring time."""
    transaction_id: str
    account_id: str
    timestamp: str
    amount: float
    risk_score: float
    decision_action: str
    signal_status: str
    reason_codes: List[str]
    modality_probabilities: Dict[str, float]
    provenance_hash: str
    dossier_hash: str
    masked_card_token: str
    masked_ip: str


class CaseAuditEvent(BaseModel):
    """Cryptographically chained audit trail log entry."""
    event_id: str
    case_id: str
    from_state: str
    to_state: str
    actor_id: str
    actor_role: str
    timestamp: str
    reason: str
    notes: Optional[str] = None
    previous_event_hash: str
    event_hash: str


class CaseCreateRequest(BaseModel):
    """Payload to create an investigation case from serving alert."""
    transaction_id: str
    account_id: str
    amount: float
    timestamp: str
    risk_score: float
    decision_action: str
    priority: CasePriority = CasePriority.HIGH
    evidence_snapshot: ImmutableEvidenceSnapshot


class CaseAssignRequest(BaseModel):
    """Request to assign or reassign a case to an analyst."""
    analyst_id: str
    actor_id: str
    actor_role: UserRole = UserRole.ANALYST
    notes: Optional[str] = None


class CaseTransitionRequest(BaseModel):
    """Request to transition case state with audit rationale."""
    target_state: CaseStatus
    actor_id: str
    actor_role: UserRole = UserRole.ANALYST
    reason: str
    notes: Optional[str] = None


class CaseResolveRequest(BaseModel):
    """Final case disposition and feedback submission."""
    resolution_state: CaseStatus
    actor_id: str
    actor_role: UserRole = UserRole.ANALYST
    confidence: float = Field(..., ge=0.0, le=1.0, description="Analyst confidence in determination [0, 1]")
    rationale: str
    investigated_fraud_scenario: Optional[str] = None  # e.g., "account_takeover", "friendly_fraud", "none"
    override_reason: Optional[str] = None


class CaseResponse(BaseModel):
    """Complete case representation returned by API."""
    case_id: str
    transaction_id: str
    account_id: str
    status: CaseStatus
    priority: CasePriority
    created_at: str
    updated_at: str
    assigned_analyst_id: Optional[str] = None
    evidence_snapshot: ImmutableEvidenceSnapshot
    audit_history: List[CaseAuditEvent]
    is_sla_breached: bool = False
    analyst_disposition: Optional[Dict[str, Any]] = None


class AnalystWorkbenchView(BaseModel):
    """Structured 4-panel workbench view for fraud investigators."""
    case_id: str
    transaction_id: str
    status: CaseStatus
    priority: CasePriority
    # Panel A: Decision Summary
    panel_a_decision: Dict[str, Any]
    # Panel B: Explainability & TreeSHAP Drivers
    panel_b_attributions: Dict[str, Any]
    # Panel C: Behavioral Timeline
    panel_c_timeline: List[Dict[str, Any]]
    # Panel D: Graph Ego-Network & Shared Infrastructure
    panel_d_graph: Dict[str, Any]
    # Security & Provenance
    provenance_hash: str
    audit_chain_valid: bool


class RetrainingRecommendation(BaseModel):
    """Model governance retraining recommendation."""
    recommendation_id: str
    generated_at: str
    trigger_reason: str
    total_feedback_labels: int
    false_positive_rate: float
    analyst_override_rate: float
    recommended_action: str  # e.g., "RECOMMEND_OFFLINE_RETRAINING", "RECOMMEND_RULE_UPDATE", "MONITOR"
    requires_approval_by: str = "SOC_MANAGER"


class SOCMetricsResponse(BaseModel):
    """Operational and human-in-the-loop performance metrics."""
    queue_depth: int
    active_cases: int
    resolved_cases_total: int
    sla_breach_count: int
    mean_time_to_resolution_minutes: float
    model_analyst_agreement_rate: float
    analyst_override_rate: float
    false_positive_rate: float
    retraining_recommendation: Optional[RetrainingRecommendation] = None
