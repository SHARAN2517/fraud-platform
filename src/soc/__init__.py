"""Phase 11 Security Operations Center (SOC) & Human-in-the-Loop Platform.

Contains:
- Configuration (SOCConfig, SOCQueueConfig, FeedbackGovernanceConfig)
- Schemas (CaseStatus, UserRole, CasePriority, CaseAuditEvent, ImmutableEvidenceSnapshot, CaseResponse, AnalystWorkbenchView, RetrainingRecommendation, SOCMetricsResponse)
- State Machine (CaseManagementEngine, InvalidStateTransitionError, UnauthorizedActionError)
- Workbench Renderer (AnalystWorkbenchRenderer)
- Feedback Loop (FeedbackLoopEngine)
- API Gateway (FastAPI app)
"""

from src.soc.analyst_workbench import AnalystWorkbenchRenderer
from src.soc.case_management import (
    CaseManagementEngine,
    InvalidStateTransitionError,
    UnauthorizedActionError,
)
from src.soc.config import FeedbackGovernanceConfig, SOCConfig, SOCQueueConfig
from src.soc.feedback_loop import FeedbackLoopEngine
from src.soc.schemas import (
    AnalystWorkbenchView,
    CaseAssignRequest,
    CaseAuditEvent,
    CaseCreateRequest,
    CasePriority,
    CaseResolveRequest,
    CaseResponse,
    CaseStatus,
    CaseTransitionRequest,
    ImmutableEvidenceSnapshot,
    RetrainingRecommendation,
    SOCMetricsResponse,
    UserRole,
)

__all__ = [
    "AnalystWorkbenchRenderer",
    "AnalystWorkbenchView",
    "CaseAssignRequest",
    "CaseAuditEvent",
    "CaseCreateRequest",
    "CaseManagementEngine",
    "CasePriority",
    "CaseResolveRequest",
    "CaseResponse",
    "CaseStatus",
    "CaseTransitionRequest",
    "FeedbackGovernanceConfig",
    "FeedbackLoopEngine",
    "ImmutableEvidenceSnapshot",
    "InvalidStateTransitionError",
    "RetrainingRecommendation",
    "SOCConfig",
    "SOCMetricsResponse",
    "SOCQueueConfig",
    "UnauthorizedActionError",
    "UserRole",
]
