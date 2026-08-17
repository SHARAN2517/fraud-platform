"""End-to-end Phase 6 Temporal Graph Intelligence Pipeline."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.graph.anomaly import GraphAnomalyScorer, GraphIsolationForestModel
from src.graph.communities import CommunityDetector
from src.graph.config import Phase6Config
from src.graph.evaluator import GraphEvaluator
from src.graph.features import GraphFeatureExtractor
from src.graph.temporal_graph import TemporalGraph
from src.models.dataset import DatasetLoader
from src.models.metrics import compute_metrics
from src.models.threshold import ThresholdOptimizer
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


class Phase6GraphPipeline:
    """Orchestrates temporal graph construction, topological feature store, anomaly scoring, and comparative benchmarks."""

    def __init__(self, config: Phase6Config | None = None) -> None:
        self.config = config or Phase6Config()
        self.graph = TemporalGraph(self.config.temporal_graph)
        self.evaluator = GraphEvaluator()
        self.scorer = GraphAnomalyScorer(self.config.anomaly)

    def run(
        self,
        dataset_path: str | Path | None = None,
        export: bool = True,
    ) -> Dict[str, Any]:
        """Execute full Phase 6 graph pipeline, benchmarks, and artifact export."""
        ds_path = Path(dataset_path or self.config.dataset_path)
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exp_dir = out_dir / "experiments"
        exp_dir.mkdir(parents=True, exist_ok=True)

        # 1. Build Point-in-Time Temporal Graph
        t0 = time.time()
        self.graph.load_from_dataset(ds_path)
        graph_build_time = time.time() - t0

        # 2. Extract Topological & Community Features for each split
        extractor = GraphFeatureExtractor(self.graph, self.config.features)
        community_detector = CommunityDetector(self.graph, self.config.communities)

        split_dfs: Dict[str, pd.DataFrame] = {}
        for split in ["train", "validation", "test", "drift_test"]:
            # Extract basic topological features
            df_feat = extractor.extract_features_for_split(ds_path, split)

            # Extract community metrics
            comm_records: List[Dict[str, Any]] = []
            txns_df = pd.read_csv(ds_path / "sql" / "transactions.csv")
            splits_df = pd.read_csv(ds_path / "auxiliary" / "splits.csv")
            split_col = "split_name" if "split_name" in splits_df.columns else "split"
            merged = txns_df.merge(splits_df[["transaction_id", split_col]], on="transaction_id")
            split_txns = merged[merged[split_col] == split].sort_values("timestamp")

            for row in split_txns.itertuples():
                comm_metrics = community_detector.compute_community_metrics(
                    account_id=str(row.account_id),
                    timestamp=str(row.timestamp),
                )
                comm_records.append(comm_metrics.to_dict())

            df_comm = pd.DataFrame(comm_records)
            df_combined = pd.concat([df_feat, df_comm], axis=1)

            # Add rule-based relational risk scores
            df_full = self.scorer.compute_relational_scores(df_combined)
            split_dfs[split] = df_full

        train_df = split_dfs["train"]
        val_df = split_dfs["validation"]
        test_df = split_dfs["test"]
        drift_df = split_dfs["drift_test"]

        # Load labels for evaluation aligned by transaction_id
        labels_df = pd.read_csv(ds_path / "sql" / "labels.csv")
        lbl_col = "fraud_label" if "fraud_label" in labels_df.columns else "is_fraud"
        labels_map = dict(zip(labels_df["transaction_id"], labels_df[lbl_col].astype(int)))

        val_y = np.array([labels_map[t] for t in val_df["transaction_id"]])
        test_y = np.array([labels_map[t] for t in test_df["transaction_id"]])
        drift_y = np.array([labels_map[t] for t in drift_df["transaction_id"]])

        # 3. Model 1: Composite Graph Anomaly Score (Rule-based relational score)
        val_comp_scores = val_df["composite_graph_anomaly_score"].to_numpy(dtype=float)
        test_comp_scores = test_df["composite_graph_anomaly_score"].to_numpy(dtype=float)
        drift_comp_scores = drift_df["composite_graph_anomaly_score"].to_numpy(dtype=float)

        opt = ThresholdOptimizer()
        thresh_comp = opt.optimize_f1(val_y, val_comp_scores).optimal_threshold
        rep_comp = compute_metrics(test_y, test_comp_scores, split_name="test", threshold=thresh_comp)
        rep_comp_drift = compute_metrics(drift_y, drift_comp_scores, split_name="drift_test", threshold=thresh_comp)

        # 4. Model 2: Graph Isolation Forest (Label-blind on graph topological features)
        t_if_start = time.time()
        iforest_model = GraphIsolationForestModel(self.config.anomaly)
        iforest_model.fit(train_df)
        iforest_train_time = time.time() - t_if_start

        val_if_scores = iforest_model.predict_score(val_df)
        thresh_if = opt.optimize_f1(val_y, val_if_scores).optimal_threshold
        test_if_scores = iforest_model.predict_score(test_df)
        drift_if_scores = iforest_model.predict_score(drift_df)

        rep_if = compute_metrics(test_y, test_if_scores, split_name="test", threshold=thresh_if)
        rep_if_drift = compute_metrics(drift_y, drift_if_scores, split_name="drift_test", threshold=thresh_if)

        if export:
            iforest_model.save(out_dir)

        # 5. Load Phase 4 XGBoost & Phase 5 Behavioral Predictions for Comparative Evaluation
        p4_loader = DatasetLoader(ds_path)
        p4_dataset = p4_loader.load_and_preprocess()
        p4_xgb = XGBoostTransactionModel()
        p4_xgb.fit(p4_dataset.train.X, p4_dataset.train.y, eval_set=(p4_dataset.val.X, p4_dataset.val.y))

        raw_test_p4_scores = p4_xgb.predict_score(p4_dataset.test.X)
        p4_test_map = dict(zip(p4_dataset.test.metadata["transaction_id"], raw_test_p4_scores))
        test_p4_scores = np.array([p4_test_map.get(t, 0.0) for t in test_df["transaction_id"]])

        raw_val_p4_scores = p4_xgb.predict_score(p4_dataset.val.X)
        p4_val_map = dict(zip(p4_dataset.val.metadata["transaction_id"], raw_val_p4_scores))
        val_p4_scores = np.array([p4_val_map.get(t, 0.0) for t in val_df["transaction_id"]])

        thresh_p4 = opt.optimize_f1(val_y, val_p4_scores).optimal_threshold
        rep_p4 = compute_metrics(test_y, test_p4_scores, split_name="test", threshold=thresh_p4)

        # Phase 5 scores aligned by transaction_id
        beh_test_file = ds_path / "behavioral" / "behavioral_scores_test.csv"
        if beh_test_file.exists():
            df_p5 = pd.read_csv(beh_test_file)
            p5_test_map = dict(zip(df_p5["transaction_id"], df_p5["behavioral_iforest_score"]))
            test_p5_scores = np.array([p5_test_map.get(t, 0.0) for t in test_df["transaction_id"]])
            rep_p5 = compute_metrics(test_y, test_p5_scores, split_name="test", threshold=0.62)
        else:
            test_p5_scores = np.zeros_like(test_y, dtype=float)
            rep_p5 = rep_p4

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
            },
            {
                "model": "Phase 5 Behavioral IF",
                "pr_auc": rep_p5.pr_auc,
                "roc_auc": rep_p5.roc_auc,
                "precision": rep_p5.precision,
                "recall": rep_p5.recall,
                "f1": rep_p5.f1,
                "threshold": 0.62,
            },
            {
                "model": "Phase 6 Composite Graph Anomaly",
                "pr_auc": rep_comp.pr_auc,
                "roc_auc": rep_comp.roc_auc,
                "precision": rep_comp.precision,
                "recall": rep_comp.recall,
                "f1": rep_comp.f1,
                "threshold": thresh_comp,
            },
            {
                "model": "Phase 6 Graph Isolation Forest",
                "pr_auc": rep_if.pr_auc,
                "roc_auc": rep_if.roc_auc,
                "precision": rep_if.precision,
                "recall": rep_if.recall,
                "f1": rep_if.f1,
                "threshold": thresh_if,
            },
        ]

        # 6. Relational Fraud Patterns & Hard-Negative Evaluation
        gt_df = pd.read_csv(ds_path / "auxiliary" / "ground_truth.csv")
        gt_map = {row["transaction_id"]: row for _, row in gt_df.iterrows()}
        test_metadata = pd.DataFrame([gt_map.get(t, {}) for t in test_df["transaction_id"]])

        p4_test_preds = (test_p4_scores >= thresh_p4).astype(int)
        p5_test_preds = (test_p5_scores >= 0.62).astype(int)
        p6_if_preds = (test_if_scores >= thresh_if).astype(int)
        p6_comp_preds = (test_comp_scores >= thresh_comp).astype(int)

        relational_patterns = self.evaluator.evaluate_relational_patterns(
            y_true=test_y,
            p4_preds=p4_test_preds,
            p5_preds=p5_test_preds,
            p6_if_preds=p6_if_preds,
            p6_comp_preds=p6_comp_preds,
            metadata=test_metadata,
        )

        legit_sharing_fpr = self.evaluator.evaluate_legitimate_sharing_fpr(
            y_true=test_y,
            p4_preds=p4_test_preds,
            p5_preds=p5_test_preds,
            p6_preds=p6_if_preds,
            df_graph_features=test_df,
        )

        # 7. Drift Comparison
        drift_comp = {
            "graph_isolation_forest": {
                "test_pr_auc": rep_if.pr_auc,
                "drift_pr_auc": rep_if_drift.pr_auc,
                "delta_pr_auc": round(rep_if_drift.pr_auc - rep_if.pr_auc, 4),
            },
            "composite_graph_anomaly": {
                "test_pr_auc": rep_comp.pr_auc,
                "drift_pr_auc": rep_comp_drift.pr_auc,
                "delta_pr_auc": round(rep_comp_drift.pr_auc - rep_comp.pr_auc, 4),
            },
        }

        # 8. Export CSVs and Reports
        if export:
            graph_data_dir = ds_path / "graph"
            graph_data_dir.mkdir(parents=True, exist_ok=True)

            # Export split feature matrices
            for split_name, s_df in split_dfs.items():
                s_df.to_csv(graph_data_dir / f"graph_features_{split_name}.csv", index=False)

            # Export prediction scores
            df_scores_test = pd.DataFrame({
                "transaction_id": test_df["transaction_id"],
                "y_true": test_y,
                "composite_graph_anomaly_score": test_comp_scores,
                "graph_isolation_forest_score": test_if_scores,
            })
            df_scores_test.to_csv(graph_data_dir / "graph_scores_test.csv", index=False)

            # Export experiment reports
            with open(exp_dir / "graph_model_comparison.json", "w", encoding="utf-8") as f:
                json.dump({
                    "models": comparison_rows,
                    "relational_fraud_patterns": [asdict(r) for r in relational_patterns],
                    "legitimate_sharing_fpr": asdict(legit_sharing_fpr),
                    "drift_comparison": drift_comp,
                }, f, indent=2)

        return {
            "comparison": comparison_rows,
            "relational_fraud_patterns": relational_patterns,
            "legitimate_sharing_fpr": legit_sharing_fpr,
            "drift_comparison": drift_comp,
            "graph_build_time_s": round(graph_build_time, 3),
        }
