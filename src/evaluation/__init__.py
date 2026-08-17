"""Scientific Research Benchmark & Empirical Evaluation Subsystem.

Contains:
- Configuration (EvaluationConfig, CostModelConfig, BootstrapConfig)
- Statistical Engine (compute_ece, compute_wilson_binomial_interval, compute_operational_cost, paired_bootstrap_difference_ci)
- Benchmark Engine (ScientificBenchmarkEngine)
"""

from src.evaluation.benchmark_engine import ScientificBenchmarkEngine
from src.evaluation.config import BootstrapConfig, CostModelConfig, EvaluationConfig
from src.evaluation.metrics import (
    compute_ece,
    compute_operational_cost,
    compute_wilson_binomial_interval,
    paired_bootstrap_difference_ci,
)

__all__ = [
    "BootstrapConfig",
    "CostModelConfig",
    "EvaluationConfig",
    "ScientificBenchmarkEngine",
    "compute_ece",
    "compute_operational_cost",
    "compute_wilson_binomial_interval",
    "paired_bootstrap_difference_ci",
]
