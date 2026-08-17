"""Hierarchical Multi-Signal Risk Fusion Engine synthesizing models, calibrators, and rules."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.fusion.calibration import MultiSignalCalibrator
from src.fusion.config import Phase8Config, StackerConfig
from src.fusion.rules import DeterministicRuleEngine, RuleEvaluationResult


@dataclass
class FusedRiskAssessment:
    """Complete output of hierarchical risk fusion for a single transaction."""
    transaction_id: str
    unified_risk_score: float              # R in [0, 1000]
    calibrated_probability: float          # P(fraud) in [0.0, 1.0]
    decision_action: str                   # "ALLOW", "STEP_UP_2FA", "MANUAL_REVIEW", "DECLINE"
    modality_probabilities: Dict[str, float]  # Calibrated P per modality
    triggered_rules: List[str]
    reason_codes: List[str]
    is_hard_override: bool


class RiskFusionEngine:
    """Hierarchical Risk Fusion Engine executing Calibration -> Meta-Stacking -> Rule Overrides."""

    def __init__(
        self,
        config: Phase8Config | None = None,
        calibrator: MultiSignalCalibrator | None = None,
        rule_engine: DeterministicRuleEngine | None = None,
    ) -> None:
        self.config = config or Phase8Config()
        self.calibrator = calibrator or MultiSignalCalibrator(method=self.config.calibration_method)
        self.rule_engine = rule_engine or DeterministicRuleEngine()
        self.meta_stacker: Optional[XGBClassifier] = None
        self.is_fitted: bool = False

    def fit_meta_stacker(
        self,
        X_train_raw: np.ndarray,
        y_train: np.ndarray,
        X_val_raw: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> RiskFusionEngine:
        """Fit calibrated meta-stacker on training set."""
        # 1. Fit Calibrator on TRAIN
        self.calibrator.fit(X_train_raw, y_train)

        # 2. Generate calibrated probability meta-features
        X_train_cal = self.calibrator.transform(X_train_raw)

        # Construct interaction features: max_prob, mean_prob, p4_p6_product, p5_p6_product
        max_col = np.max(X_train_cal, axis=1, keepdims=True)
        mean_col = np.mean(X_train_cal, axis=1, keepdims=True)
        p4_p6_prod = (X_train_cal[:, 0] * X_train_cal[:, 3]).reshape(-1, 1)
        p5_p6_prod = (X_train_cal[:, 1] * X_train_cal[:, 3]).reshape(-1, 1)
        X_train_meta = np.hstack([X_train_cal, max_col, mean_col, p4_p6_prod, p5_p6_prod])

        eval_set = None
        if X_val_raw is not None and y_val is not None:
            self.calibrator.evaluate_on_val(X_val_raw, y_val)
            X_val_cal = self.calibrator.transform(X_val_raw)
            val_max = np.max(X_val_cal, axis=1, keepdims=True)
            val_mean = np.mean(X_val_cal, axis=1, keepdims=True)
            val_p4_p6 = (X_val_cal[:, 0] * X_val_cal[:, 3]).reshape(-1, 1)
            val_p5_p6 = (X_val_cal[:, 1] * X_val_cal[:, 3]).reshape(-1, 1)
            X_val_meta = np.hstack([X_val_cal, val_max, val_mean, val_p4_p6, val_p5_p6])
            eval_set = [(X_val_meta, y_val)]

        # 3. Train meta-stacker
        self.meta_stacker = XGBClassifier(
            n_estimators=self.config.stacker.n_estimators,
            max_depth=self.config.stacker.max_depth,
            learning_rate=self.config.stacker.learning_rate,
            random_state=self.config.stacker.random_seed,
        )
        self.meta_stacker.fit(X_train_meta, y_train, eval_set=eval_set, verbose=False)

        self.is_fitted = True
        return self

    def predict_assessment(
        self,
        transaction_id: str,
        raw_modality_scores: np.ndarray,  # 1D array of shape [7]
        txn_props: Dict[str, Any] | None = None,
        device_props: Dict[str, Any] | None = None,
        address_props: Dict[str, Any] | None = None,
        graph_metrics: Dict[str, Any] | None = None,
    ) -> FusedRiskAssessment:
        """Run complete hierarchical risk fusion for a single transaction."""
        if not self.is_fitted or self.meta_stacker is None:
            raise ValueError("RiskFusionEngine is not fitted!")

        raw_2d = raw_modality_scores.reshape(1, -1)
        cal_2d = self.calibrator.transform(raw_2d)

        # Meta-features
        max_val = np.max(cal_2d, axis=1, keepdims=True)
        mean_val = np.mean(cal_2d, axis=1, keepdims=True)
        p4_p6_prod = (cal_2d[:, 0] * cal_2d[:, 3]).reshape(-1, 1)
        p5_p6_prod = (cal_2d[:, 1] * cal_2d[:, 3]).reshape(-1, 1)
        X_meta = np.hstack([cal_2d, max_val, mean_val, p4_p6_prod, p5_p6_prod])

        # 1. Base learned probability from meta-stacker
        p_meta = float(self.meta_stacker.predict_proba(X_meta)[0, 1])
        base_score = p_meta * self.config.scale_factor

        # 2. Evaluate deterministic rules
        rule_res = self.rule_engine.evaluate_transaction(
            txn_props=txn_props or {},
            device_props=device_props or {},
            address_props=address_props or {},
            graph_metrics=graph_metrics or {},
        )

        modality_probs = {
            name: float(cal_2d[0, i]) for i, name in enumerate(self.calibrator.MODALITIES)
        }

        # 3. Apply rule precedence
        if rule_res.hard_override_action is not None:
            final_score = rule_res.hard_override_score if rule_res.hard_override_score is not None else base_score
            final_p = final_score / self.config.scale_factor
            action = rule_res.hard_override_action
            is_override = True
        else:
            final_score = float(np.clip(base_score + rule_res.risk_boost_score, 0.0, self.config.scale_factor))
            final_p = final_score / self.config.scale_factor
            # Determine dynamic friction routing action
            th = self.config.thresholds
            if final_score < th.allow_max_score:
                action = "ALLOW"
            elif final_score < th.step_up_max_score:
                action = "STEP_UP_2FA"
            elif final_score < th.review_max_score:
                action = "MANUAL_REVIEW"
            else:
                action = "DECLINE"
            is_override = False

        # Assemble reason codes
        reason_codes = list(rule_res.reason_codes)
        if modality_probs.get("p4_xgb", 0.0) >= 0.80:
            reason_codes.append("RC_TRANSACTION_PAYLOAD_ANOMALY")
        if modality_probs.get("p5_behav_if", 0.0) >= 0.80:
            reason_codes.append("RC_BEHAVIORAL_SEQUENCE_DEVIATION")
        if modality_probs.get("p6_graph_if", 0.0) >= 0.80:
            reason_codes.append("RC_GRAPH_INFRASTRUCTURE_CONVERGENCE")

        return FusedRiskAssessment(
            transaction_id=transaction_id,
            unified_risk_score=round(final_score, 2),
            calibrated_probability=round(final_p, 4),
            decision_action=action,
            modality_probabilities=modality_probs,
            triggered_rules=rule_res.triggered_rules,
            reason_codes=sorted(set(reason_codes)),
            is_hard_override=is_override,
        )

    def save(self, output_dir: str | Path) -> Path:
        """Serialize complete fusion engine artifacts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.calibrator.save(out / "calibrators")

        with open(out / "meta_stacker.pkl", "wb") as f:
            pickle.dump(self.meta_stacker, f)

        with open(out / "fusion_config.json", "w", encoding="utf-8") as f:
            json.dump({
                "scale_factor": self.config.scale_factor,
                "thresholds": {
                    "allow_max_score": self.config.thresholds.allow_max_score,
                    "step_up_max_score": self.config.thresholds.step_up_max_score,
                    "review_max_score": self.config.thresholds.review_max_score,
                },
                "stacker": {
                    "n_estimators": self.config.stacker.n_estimators,
                    "max_depth": self.config.stacker.max_depth,
                    "learning_rate": self.config.stacker.learning_rate,
                },
            }, f, indent=2)

        return out

    @classmethod
    def load(cls, input_dir: str | Path) -> RiskFusionEngine:
        """Load persisted fusion engine."""
        path = Path(input_dir)
        with open(path / "fusion_config.json", "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)

        config = Phase8Config(
            scale_factor=cfg_dict["scale_factor"],
        )
        config.thresholds.allow_max_score = cfg_dict["thresholds"]["allow_max_score"]
        config.thresholds.step_up_max_score = cfg_dict["thresholds"]["step_up_max_score"]
        config.thresholds.review_max_score = cfg_dict["thresholds"]["review_max_score"]

        calibrator = MultiSignalCalibrator.load(path / "calibrators")
        engine = cls(config=config, calibrator=calibrator)

        with open(path / "meta_stacker.pkl", "rb") as f:
            engine.meta_stacker = pickle.load(f)

        engine.is_fitted = True
        return engine
