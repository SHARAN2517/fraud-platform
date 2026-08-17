"""Integration test for Phase 8 Multi-Signal Risk Fusion pipeline."""

from pathlib import Path
import pytest

from src.fusion.config import Phase8Config
from src.fusion.pipeline import Phase8FusionPipeline


def test_phase8_pipeline_execution(tmp_path: Path):
    """Verify end-to-end execution of Phase 8 Multi-Signal Risk Fusion pipeline on dev_1k."""
    config = Phase8Config(
        dataset_path="data/datasets/dev_1k",
        output_dir=str(tmp_path / "models_phase8"),
        random_seed=42,
    )

    pipeline = Phase8FusionPipeline(config)
    results = pipeline.run(dataset_path="data/datasets/dev_1k", export=True)

    assert len(results["ablation_ladder"]) == 6
    assert len(results["pattern_recalls"]) > 0
    assert results["legitimate_sharing_fpr"].total_shared_legitimate > 0
    assert results["decision_breakdown"].total_transactions > 0

    # Verify exported artifacts
    assert (tmp_path / "models_phase8" / "calibrators" / "calibrators.pkl").exists()
    assert (tmp_path / "models_phase8" / "meta_stacker.pkl").exists()
    assert (tmp_path / "models_phase8" / "fusion_config.json").exists()
    assert (tmp_path / "models_phase8" / "experiments" / "fusion_model_comparison.json").exists()
