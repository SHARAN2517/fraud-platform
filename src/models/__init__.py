"""Machine learning models subsystem.

Contains:
- Transaction ML Models (Logistic Regression, XGBoost, LightGBM, Isolation Forest)
- Evaluation and Metrics Framework
- Threshold Optimization and Probability Calibration
- Feature Family Ablation Study Engine
- Model Registry and Artifact Management
"""

from src.models.ablation import AblationExperimentResult, FeatureAblationEngine
from src.models.anomaly.isolation_forest import IsolationForestAnomalyModel
from src.models.audit import (
    FeatureSeparationEntry,
    LabelShuffleExperimentResult,
    ModelSanityAuditor,
    SanityAuditReport,
    ScoreDistributionEntry,
)
from src.models.calibration import CalibrationReport, ProbabilityCalibrator
from src.models.config import (
    CostScenario,
    IsolationForestConfig,
    LightGBMConfig,
    LogisticRegressionConfig,
    ModelEvaluationConfig,
    XGBoostConfig,
)
from src.models.dataset import DatasetLoader, PreparedDataset, SplitData
from src.models.evaluation import (
    DriftComparisonResult,
    FullModelEvaluationSummary,
    ModelEvaluator,
    PatternEvaluationResult,
)
from src.models.metrics import (
    CapacityMetric,
    ConfusionMatrixData,
    CostEvaluationResult,
    ModelMetricsReport,
    calculate_precision_at_k,
    compute_metrics,
)
from src.models.pipeline import TransactionModelingPipeline
from src.models.registry import ExperimentMetadata, ModelExperimentTracker
from src.models.threshold import ThresholdOptimizationResult, ThresholdOptimizer
from src.models.transaction_model.base import BaseTransactionModel
from src.models.transaction_model.lightgbm_model import LightGBMTransactionModel
from src.models.transaction_model.logistic import LogisticRegressionModel
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel

__all__ = [
    "AblationExperimentResult",
    "BaseTransactionModel",
    "CalibrationReport",
    "CapacityMetric",
    "ConfusionMatrixData",
    "CostEvaluationResult",
    "CostScenario",
    "DatasetLoader",
    "DriftComparisonResult",
    "ExperimentMetadata",
    "FeatureAblationEngine",
    "FullModelEvaluationSummary",
    "IsolationForestAnomalyModel",
    "IsolationForestConfig",
    "LightGBMConfig",
    "LightGBMTransactionModel",
    "LogisticRegressionConfig",
    "LogisticRegressionModel",
    "ModelEvaluationConfig",
    "ModelEvaluator",
    "ModelExperimentTracker",
    "ModelMetricsReport",
    "ModelSanityAuditor",
    "PatternEvaluationResult",
    "PreparedDataset",
    "ProbabilityCalibrator",
    "SanityAuditReport",
    "ScoreDistributionEntry",
    "SplitData",
    "ThresholdOptimizationResult",
    "ThresholdOptimizer",
    "TransactionModelingPipeline",
    "XGBoostConfig",
    "XGBoostTransactionModel",
    "calculate_precision_at_k",
    "compute_metrics",
]
