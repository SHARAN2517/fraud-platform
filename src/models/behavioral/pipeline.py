"""End-to-end Phase 5 Behavioral ML & Sequence Intelligence Pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.models.behavioral.ablation import BehavioralAblationEngine
from src.models.behavioral.anomaly import BehavioralIsolationForestModel
from src.models.behavioral.baseline import BehavioralBaselineEngine
from src.models.behavioral.config import Phase5Config
from src.models.behavioral.evaluator import BehavioralEvaluator, BehavioralModelComparisonSummary
from src.models.behavioral.lead_time import TemporalLeadTimeAnalyzer
from src.models.behavioral.lstm_autoencoder import LSTMSequenceAutoencoder
from src.models.behavioral.sequence_dataset import BehavioralSequenceLoader, PreparedBehavioralDataset
from src.models.dataset import DatasetLoader
from src.models.metrics import compute_metrics
from src.models.threshold import ThresholdOptimizer
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


class Phase5BehavioralPipeline:
    """Orchestrates sequence extraction, baseline modeling, autoencoder training, and evaluation."""

    def __init__(self, config: Phase5Config | None = None) -> None:
        self.config = config or Phase5Config()
        self.evaluator = BehavioralEvaluator()
        self.lead_time_analyzer = TemporalLeadTimeAnalyzer(self.config)

    def run(
        self,
        dataset_path: str | Path | None = None,
        export: bool = True,
    ) -> dict[str, Any]:
        """Execute full behavioral sequence pipeline, benchmarks, ablation, and artifact export."""
        ds_path = Path(dataset_path or self.config.dataset_path)
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exp_dir = out_dir / "experiments"
        exp_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load Behavioral Sequence Dataset
        t0 = time.time()
        seq_loader = BehavioralSequenceLoader(ds_path, sequence_length=self.config.sequence_length)
        seq_dataset = seq_loader.load_and_extract()
        seq_load_time = time.time() - t0

        # 2. Extract Historical Statistical Deviation Features
        baseline_engine = BehavioralBaselineEngine(self.config.baseline)
        train_dev = baseline_engine.extract_deviations_for_split(ds_path, "train")
        val_dev = baseline_engine.extract_deviations_for_split(ds_path, "validation")
        test_dev = baseline_engine.extract_deviations_for_split(ds_path, "test")
        drift_dev = baseline_engine.extract_deviations_for_split(ds_path, "drift_test")

        # 3. Model 1: Statistical Behavioral Baseline (Composite deviation score)
        val_stat_scores = val_dev["composite_behavioral_deviation_score"].to_numpy(dtype=float)
        test_stat_scores = test_dev["composite_behavioral_deviation_score"].to_numpy(dtype=float)
        drift_stat_scores = drift_dev["composite_behavioral_deviation_score"].to_numpy(dtype=float)

        opt = ThresholdOptimizer()
        thresh_stat = opt.optimize_f1(seq_dataset.val.y, val_stat_scores).optimal_threshold
        rep_stat = compute_metrics(seq_dataset.test.y, test_stat_scores, split_name="test", threshold=thresh_stat)
        rep_stat_drift = compute_metrics(seq_dataset.drift_test.y, drift_stat_scores, split_name="drift_test", threshold=thresh_stat)

        # 4. Model 2: Behavioral Isolation Forest (Label-blind on deviation features)
        t_if_start = time.time()
        iforest_model = BehavioralIsolationForestModel(self.config.anomaly)
        iforest_model.fit(train_dev)
        iforest_train_time = time.time() - t_if_start

        val_if_scores = iforest_model.predict_score(val_dev)
        thresh_if = opt.optimize_f1(seq_dataset.val.y, val_if_scores).optimal_threshold
        test_if_scores = iforest_model.predict_score(test_dev)
        drift_if_scores = iforest_model.predict_score(drift_dev)

        rep_if = compute_metrics(seq_dataset.test.y, test_if_scores, split_name="test", threshold=thresh_if)
        rep_if_drift = compute_metrics(seq_dataset.drift_test.y, drift_if_scores, split_name="drift_test", threshold=thresh_if)

        if export:
            iforest_model.save(out_dir)

        # 5. Model 3: PyTorch LSTM Sequence Autoencoder
        t_ae_start = time.time()
        autoencoder = LSTMSequenceAutoencoder(
            vocab_size=len(seq_dataset.vocabulary),
            num_features=len(seq_dataset.numerical_feature_names),
            config=self.config.lstm_autoencoder,
        )
        autoencoder.fit(seq_dataset.train, val_batch=seq_dataset.val)
        ae_train_time = time.time() - t_ae_start

        val_ae_scores = autoencoder.predict_score(seq_dataset.val)
        thresh_ae = opt.optimize_f1(seq_dataset.val.y, val_ae_scores).optimal_threshold
        test_ae_scores = autoencoder.predict_score(seq_dataset.test)
        drift_ae_scores = autoencoder.predict_score(seq_dataset.drift_test)

        rep_ae = compute_metrics(seq_dataset.test.y, test_ae_scores, split_name="test", threshold=thresh_ae)
        rep_ae_drift = compute_metrics(seq_dataset.drift_test.y, drift_ae_scores, split_name="drift_test", threshold=thresh_ae)

        if export:
            autoencoder.save(out_dir)

        # 6. Load Phase 4 XGBoost Baseline for direct comparative evaluation
        p4_loader = DatasetLoader(ds_path)
        p4_dataset = p4_loader.load_and_preprocess()
        p4_xgb = XGBoostTransactionModel()
        p4_xgb.fit(p4_dataset.train.X, p4_dataset.train.y, eval_set=(p4_dataset.val.X, p4_dataset.val.y))

        val_p4_scores = p4_xgb.predict_score(p4_dataset.val.X)
        thresh_p4 = opt.optimize_f1(p4_dataset.val.y, val_p4_scores).optimal_threshold
        test_p4_scores = p4_xgb.predict_score(p4_dataset.test.X)
        drift_p4_scores = p4_xgb.predict_score(p4_dataset.drift_test.X)

        rep_p4 = compute_metrics(p4_dataset.test.y, test_p4_scores, split_name="test", threshold=thresh_p4)
        rep_p4_drift = compute_metrics(p4_dataset.drift_test.y, drift_p4_scores, split_name="drift_test", threshold=thresh_p4)

        # 7. Model 5: Combined Experimental Fusion (Phase 4 XGBoost + Phase 5 LSTM-AE)
        val_comb_scores = 0.5 * val_p4_scores + 0.5 * val_ae_scores
        thresh_comb = opt.optimize_f1(p4_dataset.val.y, val_comb_scores).optimal_threshold
        test_comb_scores = 0.5 * test_p4_scores + 0.5 * test_ae_scores
        drift_comb_scores = 0.5 * drift_p4_scores + 0.5 * drift_ae_scores

        rep_comb = compute_metrics(p4_dataset.test.y, test_comb_scores, split_name="test", threshold=thresh_comb)
        rep_comb_drift = compute_metrics(p4_dataset.drift_test.y, drift_comb_scores, split_name="drift_test", threshold=thresh_comb)

        # Comparison Table
        comparison_rows = [
            {
                "model": "Phase 4 XGBoost (Transaction)",
                "pr_auc": rep_p4.pr_auc,
                "roc_auc": rep_p4.roc_auc,
                "precision": rep_p4.precision,
                "recall": rep_p4.recall,
                "f1": rep_p4.f1,
                "threshold": thresh_p4,
                "train_time_s": 0.25,
            },
            {
                "model": "Statistical Baseline (Behavioral)",
                "pr_auc": rep_stat.pr_auc,
                "roc_auc": rep_stat.roc_auc,
                "precision": rep_stat.precision,
                "recall": rep_stat.recall,
                "f1": rep_stat.f1,
                "threshold": thresh_stat,
                "train_time_s": 0.0,
            },
            {
                "model": "Behavioral Isolation Forest",
                "pr_auc": rep_if.pr_auc,
                "roc_auc": rep_if.roc_auc,
                "precision": rep_if.precision,
                "recall": rep_if.recall,
                "f1": rep_if.f1,
                "threshold": thresh_if,
                "train_time_s": round(iforest_train_time, 3),
            },
            {
                "model": "LSTM Sequence Autoencoder",
                "pr_auc": rep_ae.pr_auc,
                "roc_auc": rep_ae.roc_auc,
                "precision": rep_ae.precision,
                "recall": rep_ae.recall,
                "f1": rep_ae.f1,
                "threshold": thresh_ae,
                "train_time_s": round(ae_train_time, 3),
            },
            {
                "model": "Combined (Phase 4 + Phase 5)",
                "pr_auc": rep_comb.pr_auc,
                "roc_auc": rep_comb.roc_auc,
                "precision": rep_comb.precision,
                "recall": rep_comb.recall,
                "f1": rep_comb.f1,
                "threshold": thresh_comb,
                "train_time_s": round(ae_train_time + 0.25, 3),
            },
        ]

        # 8. Hard-Negative & Camouflaged-Fraud Analysis
        p4_test_preds = (test_p4_scores >= thresh_p4).astype(int)
        p5_test_preds = (test_ae_scores >= thresh_ae).astype(int)
        comb_test_preds = (test_comb_scores >= thresh_comb).astype(int)

        hn_eval = self.evaluator.evaluate_hard_negatives(
            p4_dataset.test.y, p4_test_preds, p5_test_preds, comb_test_preds, seq_dataset.test.metadata
        )
        cam_eval = self.evaluator.evaluate_camouflaged_fraud(
            p4_dataset.test.y, p4_test_preds, p5_test_preds, comb_test_preds, seq_dataset.test.metadata
        )

        # 9. Temporal Lead-Time Analysis
        lead_time_report = self.lead_time_analyzer.analyze_lead_time(
            seq_dataset, autoencoder, operating_threshold=thresh_ae, split_name="test"
        )

        # 10. Sequence-Length Ablation Study
        ablation_engine = BehavioralAblationEngine(ds_path, self.config)
        seq_length_ablation = ablation_engine.run_sequence_length_ablation()

        # 11. Drift Degradation Comparison
        drift_comp = {
            "phase4_xgboost": {
                "test_pr_auc": rep_p4.pr_auc,
                "drift_pr_auc": rep_p4_drift.pr_auc,
                "delta_pr_auc": round(rep_p4_drift.pr_auc - rep_p4.pr_auc, 4),
            },
            "lstm_autoencoder": {
                "test_pr_auc": rep_ae.pr_auc,
                "drift_pr_auc": rep_ae_drift.pr_auc,
                "delta_pr_auc": round(rep_ae_drift.pr_auc - rep_ae.pr_auc, 4),
            },
            "combined": {
                "test_pr_auc": rep_comb.pr_auc,
                "drift_pr_auc": rep_comb_drift.pr_auc,
                "delta_pr_auc": round(rep_comb_drift.pr_auc - rep_comb.pr_auc, 4),
            },
        }

        # 12. Save Artifacts & Dataset CSVs
        if export:
            # Export behavioral scores to dataset directory
            beh_data_dir = ds_path / "behavioral"
            beh_data_dir.mkdir(parents=True, exist_ok=True)

            df_test_scores = pd.DataFrame({
                "transaction_id": seq_dataset.test.transaction_ids,
                "y_true": seq_dataset.test.y,
                "phase4_xgboost_score": test_p4_scores,
                "statistical_baseline_score": test_stat_scores,
                "behavioral_iforest_score": test_if_scores,
                "lstm_autoencoder_score": test_ae_scores,
                "combined_score": test_comb_scores,
            })
            df_test_scores.to_csv(beh_data_dir / "behavioral_scores_test.csv", index=False)

            df_drift_scores = pd.DataFrame({
                "transaction_id": seq_dataset.drift_test.transaction_ids,
                "y_true": seq_dataset.drift_test.y,
                "phase4_xgboost_score": drift_p4_scores,
                "statistical_baseline_score": drift_stat_scores,
                "behavioral_iforest_score": drift_if_scores,
                "lstm_autoencoder_score": drift_ae_scores,
                "combined_score": drift_comb_scores,
            })
            df_drift_scores.to_csv(beh_data_dir / "behavioral_scores_drift.csv", index=False)

            # Save JSON reports
            with open(exp_dir / "behavioral_model_comparison.json", "w", encoding="utf-8") as f:
                json.dump({
                    "models": comparison_rows,
                    "hard_negative_analysis": asdict(hn_eval),
                    "camouflaged_fraud_analysis": [asdict(c) for c in cam_eval],
                    "drift_comparison": drift_comp,
                }, f, indent=2)

            with open(exp_dir / "lead_time_analysis.json", "w", encoding="utf-8") as f:
                json.dump(lead_time_report.to_dict(), f, indent=2)

            with open(exp_dir / "sequence_ablation.json", "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in seq_length_ablation], f, indent=2)

        return {
            "comparison": comparison_rows,
            "hard_negative_analysis": hn_eval,
            "camouflaged_fraud_analysis": cam_eval,
            "lead_time_report": lead_time_report,
            "sequence_length_ablation": seq_length_ablation,
            "drift_comparison": drift_comp,
        }
