"""Synthetic data generator for fraud detection training and evaluation.

Produces labeled datasets of normal + fraudulent transactions across
10 configurable fraud-pattern classes (FR12).

Exports:
- GeneratorConfig: Configuration parameters for dataset generation
- FraudPattern: 10 authoritative fraud-pattern classes
- CustomerSegment: 6 customer behavioral archetypes
- FraudSeverity: 4 severity categories (LOW, MEDIUM, HIGH, CRITICAL)
- BehaviorEventType: Fine-grained behavioral session event types
- SimulationOrchestrator: Full end-to-end pipeline runner
- generate_dataset: Convenience functional interface to run simulation
"""

from data.generator.config import (
    BehaviorEventType,
    CustomerSegment,
    FraudPattern,
    FraudSeverity,
    GeneratorConfig,
)
from data.generator.entities import GeneratedDataset
from data.generator.orchestrator import SimulationOrchestrator, generate_dataset

__all__ = [
    "BehaviorEventType",
    "CustomerSegment",
    "FraudPattern",
    "FraudSeverity",
    "GeneratedDataset",
    "GeneratorConfig",
    "SimulationOrchestrator",
    "generate_dataset",
]
