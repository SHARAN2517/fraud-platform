"""Registry-driven feature family ablation study engine.

Implements:
1. Progressive Cumulative Ablation (Steps A through G):
   - A: Transaction Context
   - B: + Account History
   - C: + Velocity Multi-Window
   - D: + Behavioral Deviation & Session Dynamics
   - E: + Device, Network & Payment Tokens
   - F: + Merchant, Seller & Address Geography
   - G: + Graph-Derived Tabular (Full Feature Matrix)

2. Leave-One-Family-Out Ablation:
   - Full minus Velocity
   - Full minus Behavioral
   - Full minus Device Intelligence
   - Full minus Payment Token
   - Full minus Graph-Derived Tabular
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.models.config import XGBoostConfig
from src.models.dataset import PreparedDataset
from src.models.metrics import compute_metrics
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


@dataclass
class AblationExperimentResult:
    """Performance metrics for an individual feature subset experiment."""
    experiment_name: str
    experiment_type: str  # "progressive" or "leave_one_out"
    description: str
    included_families: list[str]
    feature_count: int
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    pr_auc_delta_from_baseline: float
    pr_auc_delta_from_full: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureAblationEngine:
    """Executes systematic feature ablation experiments driven by the FeatureRegistry catalog."""

    def __init__(
        self,
        registry_path: str | Path,
        dataset: PreparedDataset,
    ) -> None:
        self.registry_path = Path(registry_path)
        self.dataset = dataset
        self.family_map: dict[str, str] = {}  # feature_name -> family
        self._load_registry()

    def _load_registry(self) -> None:
        """Load feature registry JSON and map raw features to families."""
        with open(self.registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for f_name, meta in data["features"].items():
            self.family_map[f_name] = meta.get("family", "other")

    def _get_encoded_cols_for_families(self, families: set[str]) -> list[str]:
        """Resolve encoded DataFrame columns belonging to specified feature families."""
        selected_cols: list[str] = []
        for col in self.dataset.feature_names:
            # Match encoded column prefix to raw feature name
            matched_family = "other"
            for raw_f, fam in self.family_map.items():
                if col == raw_f or col.startswith(f"{raw_f}_"):
                    matched_family = fam
                    break
            if matched_family in families:
                selected_cols.append(col)
        return selected_cols

    def run_ablation_study(self) -> tuple[list[AblationExperimentResult], list[AblationExperimentResult]]:
        """Run both progressive and leave-one-out ablation experiments."""
        # 1. Progressive Cumulative Ablation Experiments
        prog_steps = [
            ("Exp_A_Context", ["transaction_context", "temporal_cyclical"], "Transaction Context + Temporal"),
            ("Exp_B_Account", ["transaction_context", "temporal_cyclical", "account_history"], "+ Account History"),
            ("Exp_C_Velocity", ["transaction_context", "temporal_cyclical", "account_history", "velocity"], "+ Velocity Multi-Window"),
            ("Exp_D_Behavioral", ["transaction_context", "temporal_cyclical", "account_history", "velocity", "session_dynamics", "behavioral_deviation"], "+ Behavioral & Session"),
            ("Exp_E_Entity", ["transaction_context", "temporal_cyclical", "account_history", "velocity", "session_dynamics", "behavioral_deviation", "device_intelligence", "network_ip", "payment_token"], "+ Device, Network, Payment"),
            ("Exp_F_MerchantAddress", ["transaction_context", "temporal_cyclical", "account_history", "velocity", "session_dynamics", "behavioral_deviation", "device_intelligence", "network_ip", "payment_token", "merchant_seller", "address_geography"], "+ Merchant, Seller, Address"),
            ("Exp_G_Full_Graph", ["transaction_context", "temporal_cyclical", "account_history", "velocity", "session_dynamics", "behavioral_deviation", "device_intelligence", "network_ip", "payment_token", "merchant_seller", "address_geography", "graph_tabular"], "+ Graph Tabular (Full Model)"),
        ]

        progressive_results: list[AblationExperimentResult] = []
        baseline_pr_auc = 0.0

        for idx, (exp_id, fam_list, desc) in enumerate(prog_steps):
            cols = self._get_encoded_cols_for_families(set(fam_list))
            if not cols:
                continue

            X_tr = self.dataset.train.X[cols]
            X_val = self.dataset.val.X[cols]
            X_te = self.dataset.test.X[cols]

            model = XGBoostTransactionModel(XGBoostConfig(random_state=42))
            model.fit(X_tr, self.dataset.train.y, eval_set=(X_val, self.dataset.val.y))

            scores = model.predict_score(X_te)
            rep = compute_metrics(self.dataset.test.y, scores, split_name="test")

            if idx == 0:
                baseline_pr_auc = rep.pr_auc

            progressive_results.append(AblationExperimentResult(
                experiment_name=exp_id,
                experiment_type="progressive",
                description=desc,
                included_families=fam_list,
                feature_count=len(cols),
                pr_auc=rep.pr_auc,
                roc_auc=rep.roc_auc,
                precision=rep.precision,
                recall=rep.recall,
                f1=rep.f1,
                pr_auc_delta_from_baseline=round(rep.pr_auc - baseline_pr_auc, 4),
                pr_auc_delta_from_full=0.0,  # Will update after full model run
            ))

        full_pr_auc = progressive_results[-1].pr_auc if progressive_results else 0.0
        for r in progressive_results:
            r.pr_auc_delta_from_full = round(r.pr_auc - full_pr_auc, 4)

        # 2. Leave-One-Family-Out Experiments
        all_fams = set(self.family_map.values())
        leave_out_targets = ["velocity", "behavioral_deviation", "device_intelligence", "payment_token", "graph_tabular"]
        leave_one_out_results: list[AblationExperimentResult] = []

        for excluded in leave_out_targets:
            kept_fams = all_fams - {excluded}
            cols = self._get_encoded_cols_for_families(kept_fams)
            if not cols:
                continue

            X_tr = self.dataset.train.X[cols]
            X_val = self.dataset.val.X[cols]
            X_te = self.dataset.test.X[cols]

            model = XGBoostTransactionModel(XGBoostConfig(random_state=42))
            model.fit(X_tr, self.dataset.train.y, eval_set=(X_val, self.dataset.val.y))

            scores = model.predict_score(X_te)
            rep = compute_metrics(self.dataset.test.y, scores, split_name="test")

            leave_one_out_results.append(AblationExperimentResult(
                experiment_name=f"Full_minus_{excluded}",
                experiment_type="leave_one_out",
                description=f"Full feature set excluding {excluded}",
                included_families=sorted(list(kept_fams)),
                feature_count=len(cols),
                pr_auc=rep.pr_auc,
                roc_auc=rep.roc_auc,
                precision=rep.precision,
                recall=rep.recall,
                f1=rep.f1,
                pr_auc_delta_from_baseline=round(rep.pr_auc - baseline_pr_auc, 4),
                pr_auc_delta_from_full=round(rep.pr_auc - full_pr_auc, 4),
            ))

        return progressive_results, leave_one_out_results
