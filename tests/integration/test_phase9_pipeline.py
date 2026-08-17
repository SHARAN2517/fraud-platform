"""Integration tests for Phase 9 Explainability & Dossier Generation Pipeline."""

from pathlib import Path
import pytest

from src.explain.config import ExplanationConfig
from src.explain.pipeline import Phase9ExplainerPipeline


def test_phase9_pipeline_dossier_generation(tmp_path: Path):
    """Verify end-to-end execution of Phase 9 pipeline on dev_1k."""
    config = ExplanationConfig(
        dataset_path="data/datasets/dev_1k",
        output_dir=str(tmp_path / "models_phase9"),
        random_seed=42,
    )

    pipeline = Phase9ExplainerPipeline(config)

    # 1. Single transaction explanation
    dossier = pipeline.explain_transaction("TXN-003776", split_name="test")
    assert dossier.transaction_id == "TXN-003776"
    assert dossier.unified_risk_score >= 0.0
    assert len(dossier.reason_codes) > 0
    assert dossier.explanation_validation.is_point_in_time_valid

    # Export formats
    json_path = dossier.to_json(tmp_path / "dossier.json")
    md_path = dossier.to_markdown(tmp_path / "investigation.md")
    assert json_path.exists()
    assert md_path.exists()

    # 2. Batch explanation run
    batch_res = pipeline.run_batch_explanations(split_name="test", max_samples=10, export=True)
    assert batch_res["total_explained"] == 10
    assert len(batch_res["top_global_features"]) > 0
    assert (tmp_path / "models_phase9" / "global_shap_summary.json").exists()
