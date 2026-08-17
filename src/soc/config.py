"""Configuration parameters for SOC and Human-in-the-Loop subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SOCQueueConfig:
    """Settings for case queue priority and SLA deadlines."""
    high_priority_sla_hours: float = 2.0
    medium_priority_sla_hours: float = 8.0
    low_priority_sla_hours: float = 24.0
    auto_escalation_sla_breach: bool = True
    max_active_cases_per_analyst: int = 15


@dataclass
class FeedbackGovernanceConfig:
    """Settings for label feedback storage and retraining triggers."""
    feedback_dir: str = "data/feedback/analyst_labels"
    min_labels_for_retraining_recommendation: int = 25
    false_positive_drift_threshold: float = 0.15
    analyst_override_alert_threshold: float = 0.20
    require_senior_approval_for_retraining: bool = True


@dataclass
class SOCConfig:
    """Master configuration for Phase 11 Security Operations Center."""
    service_name: str = "fraud-soc-service"
    service_version: str = "1.0.0"
    dataset_path: str = "data/datasets/dev_1k"
    models_dir: str = "models"
    output_dir: str = "models/phase11"
    queue: SOCQueueConfig = field(default_factory=SOCQueueConfig)
    feedback: FeedbackGovernanceConfig = field(default_factory=FeedbackGovernanceConfig)
