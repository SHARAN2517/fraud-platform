"""Integration test for Phase 7 Point-in-Time Heterogeneous GNN Pipeline."""

from pathlib import Path
import pytest

from src.models.gnn.config import Phase7Config
from src.models.gnn.pipeline import Phase7GNNPipeline


def test_phase7_pipeline_execution(tmp_path: Path):
    """Verify end-to-end execution of Phase 7 GNN pipeline on dev_1k."""
    config = Phase7Config(
        dataset_path="data/datasets/dev_1k",
        output_dir=str(tmp_path / "models_phase7"),
        random_seed=42,
    )
    config.training.epochs = 5  # Quick test run

    pipeline = Phase7GNNPipeline(config)
    results = pipeline.run(dataset_path="data/datasets/dev_1k", export=True)

    assert len(results["comparison"]) == 6
    assert len(results["pattern_recalls"]) > 0
    assert results["legitimate_sharing_fpr"].total_shared_legitimate > 0
    assert results["latent_space_topology"] is not None

    # Check exported artifacts
    assert (tmp_path / "models_phase7" / "hetero_graphsage.pt").exists()
    assert (tmp_path / "models_phase7" / "hetero_gat.pt").exists()
    assert (tmp_path / "models_phase7" / "gnn_multimodal.pt").exists()
    assert (tmp_path / "models_phase7" / "experiments" / "gnn_model_comparison.json").exists()
