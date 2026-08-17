"""Phase 8 Multi-Signal Risk Fusion Engine.

Contains:
- Configuration (Phase8Config, StackerConfig, FusionThresholdConfig)
- Score Alignment (ScoreAlignmentEngine, AlignedModalityScores)
- Multi-Signal Calibrator (MultiSignalCalibrator, ModalityScoreCalibrator)
- Deterministic Rule Engine (DeterministicRuleEngine, RuleEvaluationResult)
- Hierarchical Risk Fusion Engine (RiskFusionEngine, FusedRiskAssessment)
- Dynamic Decision Router (DecisionRouter, DecisionRoutingBreakdown)
- Comparative Evaluator (FusionEvaluator, FusionPatternRecallRecord, FusionLegitimateSharingFPR)
- Pipeline Orchestrator (Phase8FusionPipeline)
"""

from src.fusion.alignment import AlignedModalityScores, ScoreAlignmentEngine
from src.fusion.calibration import ModalityScoreCalibrator, MultiSignalCalibrator
from src.fusion.config import (
    FusionThresholdConfig,
    Phase8Config,
    StackerConfig,
)
from src.fusion.engine import FusedRiskAssessment, RiskFusionEngine
from src.fusion.evaluator import (
    FusionEvaluator,
    FusionLegitimateSharingFPR,
    FusionPatternRecallRecord,
)
from src.fusion.pipeline import Phase8FusionPipeline
from src.fusion.router import DecisionRoutingBreakdown, DecisionRouter
from src.fusion.rules import DeterministicRuleEngine, RuleEvaluationResult

__all__ = [
    "AlignedModalityScores",
    "DecisionRouter",
    "DecisionRoutingBreakdown",
    "DeterministicRuleEngine",
    "FusedRiskAssessment",
    "FusionEvaluator",
    "FusionLegitimateSharingFPR",
    "FusionPatternRecallRecord",
    "FusionThresholdConfig",
    "ModalityScoreCalibrator",
    "MultiSignalCalibrator",
    "Phase8Config",
    "Phase8FusionPipeline",
    "RiskFusionEngine",
    "RuleEvaluationResult",
    "ScoreAlignmentEngine",
    "StackerConfig",
]
