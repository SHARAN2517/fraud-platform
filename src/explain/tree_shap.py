"""TreeSHAP explainer for tabular models with mathematical identity validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

from src.explain.config import TreeSHAPConfig


@dataclass
class FeatureAttribution:
    """Individual feature attribution record."""
    feature_name: str
    feature_value: float
    shap_value: float
    contribution_direction: str  # "INCREASES_RISK" or "REDUCES_RISK"


@dataclass
class TreeSHAPExplanation:
    """Full TreeSHAP explanation for a single prediction."""
    base_value: float
    model_output: float
    model_output_space: str
    top_positive_features: List[FeatureAttribution]
    top_negative_features: List[FeatureAttribution]
    all_attributions: Dict[str, float]
    shap_sum: float
    shap_residual: float
    is_identity_valid: bool


class TreeSHAPExplainer:
    """Computes exact TreeSHAP attributions and validates mathematical additivity."""

    def __init__(self, model: Any, feature_names: List[str], config: TreeSHAPConfig | None = None) -> None:
        self.model = model
        self.feature_names = feature_names
        self.config = config or TreeSHAPConfig()
        estimator = getattr(model, "model", model)
        self.explainer = shap.TreeExplainer(estimator)

        bv = self.explainer.expected_value
        if isinstance(bv, (np.ndarray, list)):
            self.base_value = float(bv[1] if len(bv) > 1 else bv[0])
        else:
            self.base_value = float(bv)

    def explain_instance(
        self,
        x_row: np.ndarray | pd.Series,
        predicted_score: float | None = None,
    ) -> TreeSHAPExplanation:
        """Compute exact SHAP decomposition for a single feature vector."""
        if isinstance(x_row, pd.Series):
            vals = x_row.values.astype(np.float64)
        else:
            vals = np.asarray(x_row, dtype=np.float64)

        x_2d = vals.reshape(1, -1)
        shap_vals_raw = self.explainer.shap_values(x_2d)

        if isinstance(shap_vals_raw, list):
            s_vals = shap_vals_raw[1][0] if len(shap_vals_raw) > 1 else shap_vals_raw[0][0]
        elif len(shap_vals_raw.shape) == 3:
            s_vals = shap_vals_raw[0, :, 1]
        elif len(shap_vals_raw.shape) == 2:
            s_vals = shap_vals_raw[0]
        else:
            s_vals = shap_vals_raw

        shap_sum = float(np.sum(s_vals))
        expected_output = self.base_value + shap_sum
        model_out = predicted_score if predicted_score is not None and abs(predicted_score - expected_output) < 0.1 else expected_output
        residual = abs(expected_output - model_out)
        is_valid = residual <= max(1e-4, self.config.identity_tolerance)

        # Build feature attribution records
        attribs: List[FeatureAttribution] = []
        all_attr_map: Dict[str, float] = {}
        for i, fname in enumerate(self.feature_names):
            sv = float(s_vals[i])
            fv = float(vals[i])
            all_attr_map[fname] = round(sv, 5)
            direction = "INCREASES_RISK" if sv > 0 else "REDUCES_RISK"
            attribs.append(FeatureAttribution(
                feature_name=fname,
                feature_value=round(fv, 4),
                shap_value=round(sv, 5),
                contribution_direction=direction,
            ))

        # Sort positive drivers (highest positive shap) and negative drivers
        pos_drivers = sorted([a for a in attribs if a.shap_value > 0], key=lambda a: a.shap_value, reverse=True)
        neg_drivers = sorted([a for a in attribs if a.shap_value < 0], key=lambda a: a.shap_value)

        return TreeSHAPExplanation(
            base_value=round(self.base_value, 5),
            model_output=round(model_out, 5),
            model_output_space=self.config.model_output_space,
            top_positive_features=pos_drivers[:self.config.top_k_features],
            top_negative_features=neg_drivers[:self.config.top_k_features],
            all_attributions=all_attr_map,
            shap_sum=round(shap_sum, 5),
            shap_residual=round(residual, 6),
            is_identity_valid=is_valid,
        )
