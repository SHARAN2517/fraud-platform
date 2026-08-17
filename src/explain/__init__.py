"""Phase 9 Explainability & SHAP Subsystem.

Contains:
- Configuration (ExplanationConfig, TreeSHAPConfig)
- TreeSHAP Explainer (TreeSHAPExplainer, TreeSHAPExplanation, FeatureAttribution)
- Sequence Attribution (BehavioralSequenceExplainer, BehavioralSequenceExplanation, SequenceEventContribution)
- Graph Attribution (GraphRelationalExplainer, GraphSubgraphExplanation, SharedEntityDetail)
- Modality Attribution (ModalityAttributionExplainer, HierarchicalModalityAttribution, ModalityInfluence)
- Reason Codes (ReasonCodeEngine, StructuredReasonCode)
- Transaction Dossier (TransactionDossier, ExplanationValidationReport)
- Pipeline Orchestrator (Phase9ExplainerPipeline)
"""

from src.explain.config import ExplanationConfig, TreeSHAPConfig
from src.explain.dossier import ExplanationValidationReport, TransactionDossier
from src.explain.graph_attribution import (
    GraphRelationalExplainer,
    GraphSubgraphExplanation,
    SharedEntityDetail,
)
from src.explain.modality_attribution import (
    HierarchicalModalityAttribution,
    ModalityAttributionExplainer,
    ModalityInfluence,
)
from src.explain.pipeline import Phase9ExplainerPipeline
from src.explain.reason_codes import ReasonCodeEngine, StructuredReasonCode
from src.explain.sequence_attribution import (
    BehavioralSequenceExplainer,
    BehavioralSequenceExplanation,
    SequenceEventContribution,
)
from src.explain.tree_shap import (
    FeatureAttribution,
    TreeSHAPExplainer,
    TreeSHAPExplanation,
)

__all__ = [
    "BehavioralSequenceExplainer",
    "BehavioralSequenceExplanation",
    "ExplanationConfig",
    "ExplanationValidationReport",
    "FeatureAttribution",
    "GraphRelationalExplainer",
    "GraphSubgraphExplanation",
    "HierarchicalModalityAttribution",
    "ModalityAttributionExplainer",
    "ModalityInfluence",
    "Phase9ExplainerPipeline",
    "ReasonCodeEngine",
    "SequenceEventContribution",
    "SharedEntityDetail",
    "StructuredReasonCode",
    "TransactionDossier",
    "TreeSHAPConfig",
    "TreeSHAPExplainer",
    "TreeSHAPExplanation",
]
