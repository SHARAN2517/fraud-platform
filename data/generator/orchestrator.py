"""Simulation orchestrator coordinating the full synthetic data pipeline.

Pipeline stages:
1. Initialize deterministic RNG & ID counters from config.
2. Generate all entity distributions (EntityGenerator).
3. Generate legitimate behavioral timelines & sessions (BehaviorEngine).
4. Inject 10 temporal fraud scenarios (FraudEngine).
5. Generate and reconcile all labels & ground truth (LabelGenerator).
6. Build graph nodes and deduplicated relationships (RelationshipBuilder).
7. Validate the entire dataset for schema, temporal, graph, and anti-leakage integrity (DatasetValidator).
8. Export SQL tables, graph CSVs, research auxiliary files, and summary report (DatasetExporter).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from data.generator.behavior import BehaviorEngine
from data.generator.config import GeneratorConfig
from data.generator.entities import EntityGenerator, GeneratedDataset, IdCounter
from data.generator.export import DatasetExporter
from data.generator.fraud_scenarios import FraudEngine
from data.generator.labels import LabelGenerator
from data.generator.relationships import RelationshipBuilder
from data.generator.validation import DatasetValidator, ValidationReport


class SimulationOrchestrator:
    """End-to-end pipeline orchestrator for synthetic fraud simulation."""

    def __init__(self, config: GeneratorConfig | None = None) -> None:
        self.config = config or GeneratorConfig()

    def run(self, export: bool = True, output_dir: str | Path | None = None) -> tuple[GeneratedDataset, ValidationReport, dict[str, Any]]:
        """Run the complete simulation pipeline."""
        rng = np.random.default_rng(self.config.random_seed)
        ids = IdCounter()

        # Step 1: Generate Entities
        entity_gen = EntityGenerator(self.config, rng, ids)
        dataset = entity_gen.generate_all()

        # Step 2: Generate Legitimate Behavioral Timelines
        behavior_engine = BehaviorEngine(dataset, rng, ids)
        behavior_engine.generate_timelines()

        # Step 3: Inject Fraud Scenarios
        fraud_engine = FraudEngine(dataset, rng, ids)
        fraud_engine.inject_fraud()

        # Step 4: Reconcile Labels
        label_gen = LabelGenerator(dataset, ids)
        label_gen.generate_and_reconcile_labels()

        # Step 5: Build Graph
        rel_builder = RelationshipBuilder(dataset)
        rel_builder.build_graph()

        # Step 6: Validate Dataset
        validator = DatasetValidator(dataset)
        report = validator.validate()

        # Step 7: Export
        summary: dict[str, Any] = {}
        if export:
            exporter = DatasetExporter(dataset, output_dir=output_dir)
            summary = exporter.export_all(validation_report=report.to_dict())

        return dataset, report, summary


def generate_dataset(
    config: GeneratorConfig | None = None,
    export: bool = True,
    output_dir: str | Path | None = None,
) -> tuple[GeneratedDataset, ValidationReport, dict[str, Any]]:
    """Convenience functional interface to run simulation."""
    orchestrator = SimulationOrchestrator(config)
    return orchestrator.run(export=export, output_dir=output_dir)
