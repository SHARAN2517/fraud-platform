"""Phase 10 Real-Time Serving Architecture.

Contains:
- Configuration (ServingConfig, DeadlineBudgetConfig)
- Schemas (ScoreRequest, ScoreResponse, ExplainRequest, ExplainResponse, HealthResponse)
- State Cache (PointInTimeStateCache, AccountPointInTimeState)
- Online Features (OnlineFeatureExtractor)
- Manifest (ProvenanceManifestEngine)
- Degradation (DegradationPolicyEngine, DegradationState, DeadlineManager)
- Telemetry (TelemetryCollector)
- Service (RealTimeServingCoordinator)
- API Gateway (FastAPI app)
"""

from src.serving.cache import AccountPointInTimeState, PointInTimeStateCache
from src.serving.config import DeadlineBudgetConfig, ServingConfig
from src.serving.degradation import (
    DeadlineManager,
    DegradationEvaluation,
    DegradationPolicyEngine,
    DegradationState,
)
from src.serving.manifest import ProvenanceManifestEngine
from src.serving.online_features import OnlineFeatureExtractor
from src.serving.schemas import (
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    LatencyBreakdown,
    ModalityScoreDetail,
    ProvenanceManifest,
    ScoreRequest,
    ScoreResponse,
    TransactionPayload,
)
from src.serving.service import RealTimeServingCoordinator
from src.serving.telemetry import TelemetryCollector

__all__ = [
    "AccountPointInTimeState",
    "DeadlineBudgetConfig",
    "DeadlineManager",
    "DegradationEvaluation",
    "DegradationPolicyEngine",
    "DegradationState",
    "ExplainRequest",
    "ExplainResponse",
    "HealthResponse",
    "LatencyBreakdown",
    "ModalityScoreDetail",
    "OnlineFeatureExtractor",
    "PointInTimeStateCache",
    "ProvenanceManifest",
    "ProvenanceManifestEngine",
    "RealTimeServingCoordinator",
    "ScoreRequest",
    "ScoreResponse",
    "ServingConfig",
    "TelemetryCollector",
    "TransactionPayload",
]
