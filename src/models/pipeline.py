"""End-to-end training, comparative evaluation, calibration, thresholding, ablation, and export pipeline."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.models.ablation import FeatureAblationEngine
from src.models.anomaly.isolation_forest import IsolationForestAnomalyModel
from src.models.calibration import ProbabilityCalibrator
from src.models.config import ModelEvaluationConfig
from src.models.dataset import DatasetLoader, PreparedDataset
from src.models.evaluation import FullModelEvaluationSummary, ModelEvaluator, PatternEvaluationResult
from src.models.metrics import compute_metrics
from src.models.registry import ExperimentMetadata, ModelExperimentTracker
from src.models.threshold import ThresholdOptimizer
from src.models.transaction_model.base import BaseTransactionModel
from src.models.transaction_model.lightgbm_model import LightGBMTransactionModel
from src.models.transaction_model.logistic import LogisticRegressionModel
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


class TransactionModelingPipeline:
    """Orchestrator for transaction ML model training, benchmarking, and ablation."""

    def __init__(self, config: ModelEvaluationConfig | None = None) -> None:
        self.config = config or ModelEvaluationConfig()
        self.evaluator = ModelEvaluator(self.config)
        self.tracker = ModelExperimentTracker(self.config.output_dir)

    def run(
        self,
        dataset_path: str | Path | None = None,
        export: bool = True,
    ) -> dict[str, Any]:
        """Execute full training ladder, evaluation, ablation, and artifact export."""
        ds_path = Path(dataset_path or self.config.dataset_path)

        # 1. Load Dataset
        t0 = time.time()
        loader = DatasetLoader(ds_path)
        dataset = loader.load_and_preprocess()
        load_time = time.time() - t0

        # Models to train
        models: list[BaseTransactionModel] = [
            LogisticRegressionModel(self.config.logistic),
            XGBoostTransactionModel(self.config.xgboost),
            LightGBMTransactionModel(self.config.lightgbm),
            IsolationForestAnomalyModel(self.config.isolation_forest),
        ]

        model_summaries: list[FullModelEvaluationSummary] = []
        comparison_rows: list[dict[str, Any]] = []

        # Add Random Baseline row for reference
        y_test = dataset.test.y
        test_prev = float(np.mean(y_test))
        rng = np.random.default_rng(self.config.random_seed)
        rand_scores = rng.uniform(0, 1, size=len(y_test))
        rand_rep = compute_metrics(y_test, rand_scores, split_name="test", threshold=0.5)

        comparison_rows.append({
            "model": "Random Baseline",
            "pr_auc": rand_rep.pr_auc,
            "roc_auc": rand_rep.roc_auc,
            "precision": rand_rep.precision,
            "recall": rand_rep.recall,
            "f1": rand_rep.f1,
            "threshold": 0.5,
            "training_time_s": 0.0,
            "inference_latency_ms": 0.0,
            "model_size_kb": 0.0,
        })

        # 2. Train and Evaluate Models
        for model in models:
            # Training time
            t_train_start = time.time()
            if model.name in ("xgboost", "lightgbm"):
                model.fit(
                    dataset.train.X,
                    dataset.train.y,
                    eval_set=(dataset.val.X, dataset.val.y),
                )
            elif model.name == "isolation_forest":
                # Label-free fitting strictly on X_train
                model.fit(dataset.train.X)
            else:
                model.fit(dataset.train.X, dataset.train.y)
            train_duration = time.time() - t_train_start

            # Validation Predictions & Threshold Optimization (Validation-only)
            val_scores_raw = model.predict_score(dataset.val.X)
            thresh_opt = ThresholdOptimizer()
            opt_result = thresh_opt.optimize_f1(dataset.val.y, val_scores_raw)
            chosen_threshold = opt_result.optimal_threshold

            # Calibration Selection on Validation (Validation-only)
            calibrator = ProbabilityCalibrator()
            calibrator, cal_report = calibrator.evaluate_and_select(
                dataset.val.y, val_scores_raw, model_name=model.name
            )

            # Validation metrics
            val_metrics = compute_metrics(
                dataset.val.y,
                val_scores_raw,
                split_name="validation",
                threshold=chosen_threshold,
                capacities=self.config.review_capacities,
                cost_scenarios=self.config.cost_scenarios,
            )

            # Test Predictions & Latency Measurement
            t_inf_start = time.time()
            test_scores_raw = model.predict_score(dataset.test.X)
            inf_latency_ms = ((time.time() - t_inf_start) / len(dataset.test.X)) * 1000.0

            test_metrics = compute_metrics(
                dataset.test.y,
                test_scores_raw,
                split_name="test",
                threshold=chosen_threshold,
                capacities=self.config.review_capacities,
                cost_scenarios=self.config.cost_scenarios,
            )

            # Drift Test Predictions (Strictly Out-of-Distribution evaluation)
            drift_scores_raw = model.predict_score(dataset.drift_test.X)
            drift_metrics = compute_metrics(
                dataset.drift_test.y,
                drift_scores_raw,
                split_name="drift_test",
                threshold=chosen_threshold,
                capacities=self.config.review_capacities,
                cost_scenarios=self.config.cost_scenarios,
            )

            # Pattern-Level Evaluation (Test and Drift)
            test_preds = (test_scores_raw >= chosen_threshold).astype(int)
            drift_preds = (drift_scores_raw >= chosen_threshold).astype(int)

            test_patterns = self.evaluator.evaluate_patterns(
                dataset.test.y, test_preds, dataset.test.metadata
            )
            drift_patterns = self.evaluator.evaluate_patterns(
                dataset.drift_test.y, drift_preds, dataset.drift_test.metadata
            )

            drift_comp = self.evaluator.compare_drift(
                model.name, test_metrics, drift_metrics, test_patterns, drift_patterns
            )

            # Save model artifact if export enabled
            model_size_bytes = 0
            if export:
                art_dir = model.save(self.config.output_dir)
                for f in art_dir.glob("*"):
                    model_size_bytes += f.stat().st_size

            summary = FullModelEvaluationSummary(
                model_name=model.name,
                model_version=model.version,
                training_time_seconds=train_duration,
                inference_latency_ms=inf_latency_ms,
                model_size_bytes=model_size_bytes,
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                drift_metrics=drift_metrics,
                optimal_threshold=chosen_threshold,
                test_pattern_breakdown=test_patterns,
                drift_pattern_breakdown=drift_patterns,
                drift_comparison=drift_comp,
            )
            model_summaries.append(summary)

            comparison_rows.append({
                "model": model.name,
                "pr_auc": test_metrics.pr_auc,
                "roc_auc": test_metrics.roc_auc,
                "precision": test_metrics.precision,
                "recall": test_metrics.recall,
                "f1": test_metrics.f1,
                "threshold": chosen_threshold,
                "training_time_s": round(train_duration, 4),
                "inference_latency_ms": round(inf_latency_ms, 4),
                "model_size_kb": round(model_size_bytes / 1024.0, 2),
            })

            # Log experiment metadata
            exp_meta = ExperimentMetadata(
                experiment_id=f"{model.name}_v{model.version}",
                model_name=model.name,
                model_version=model.version,
                dataset_name=ds_path.name,
                feature_registry_version=dataset.registry_version,
                feature_count=len(dataset.feature_names),
                train_split_rows=len(dataset.train.X),
                validation_split_rows=len(dataset.val.X),
                test_split_rows=len(dataset.test.X),
                drift_split_rows=len(dataset.drift_test.X),
                random_seed=self.config.random_seed,
                hyperparameters={},
                optimal_threshold=chosen_threshold,
                validation_pr_auc=val_metrics.pr_auc,
                test_pr_auc=test_metrics.pr_auc,
                test_roc_auc=test_metrics.roc_auc,
                test_precision=test_metrics.precision,
                test_recall=test_metrics.recall,
                test_f1=test_metrics.f1,
                drift_pr_auc=drift_metrics.pr_auc,
                drift_pr_auc_delta=drift_comp.pr_auc_delta,
                training_time_seconds=train_duration,
                inference_latency_ms=inf_latency_ms,
            )
            if export:
                self.tracker.log_experiment(exp_meta)

        # 3. Run Feature Ablation Study
        reg_file = ds_path / "features" / "feature_registry.json"
        ablation_engine = FeatureAblationEngine(reg_file, dataset)
        prog_ablation, loo_ablation = ablation_engine.run_ablation_study()

        if export:
            # Save comparison summary
            self.tracker.save_comparison_summary({
                "models": comparison_rows,
                "detailed_summaries": [s.to_dict() for s in model_summaries],
            })
            # Save ablation summary
            self.tracker.save_ablation_summary({
                "progressive_ablation": [r.to_dict() for r in prog_ablation],
                "leave_one_out_ablation": [r.to_dict() for r in loo_ablation],
            })
            # Save drift summary
            self.tracker.save_drift_summary({
                s.model_name: asdict(s.drift_comparison) for s in model_summaries
            })

        return {
            "comparison": comparison_rows,
            "model_summaries": model_summaries,
            "progressive_ablation": prog_ablation,
            "leave_one_out_ablation": loo_ablation,
            "dataset_info": {
                "name": ds_path.name,
                "train_rows": len(dataset.train.X),
                "val_rows": len(dataset.val.X),
                "test_rows": len(dataset.test.X),
                "drift_rows": len(dataset.drift_test.X),
                "feature_count": len(dataset.feature_names),
            },
        }
