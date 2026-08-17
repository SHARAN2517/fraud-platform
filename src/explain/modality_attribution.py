"""Two-layer hierarchical modality attribution for Multi-Signal Risk Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from src.fusion.engine import FusedRiskAssessment, RiskFusionEngine


@dataclass
class ModalityInfluence:
    """Marginal influence of an individual modality on the final fused decision."""
    modality_name: str
    calibrated_probability: float
    meta_stacker_shap: float
    risk_point_contribution: float
    relative_influence_pct: float


@dataclass
class HierarchicalModalityAttribution:
    """Complete two-layer modality attribution for a fused transaction assessment."""
    transaction_id: str
    unified_risk_score: float
    calibrated_probability: float
    is_hard_override: bool
    base_fusion_score: float
    rule_override_score: Optional[float]
    modality_influences: List[ModalityInfluence]
    dominant_risk_modality: str
    attribution_narrative: str


class ModalityAttributionExplainer:
    """Explains how each upstream modality influenced the meta-stacker decision."""

    MODALITY_LABELS = {
        "p4_xgb": "Transaction ML (Phase 4)",
        "p5_behav_if": "Behavioral Sequence IF (Phase 5)",
        "p5_lstm_ae": "Behavioral LSTM-AE (Phase 5)",
        "p6_graph_if": "Graph Topology IF (Phase 6)",
        "p6_composite": "Graph Rule Anomaly (Phase 6)",
        "p7_graphsage": "Heterogeneous GraphSAGE (Phase 7)",
        "p7_gat": "Heterogeneous GAT (Phase 7)",
    }

    def __init__(self, fusion_engine: RiskFusionEngine) -> None:
        self.engine = fusion_engine
        # Initialize TreeExplainer on meta-stacker if tree-based
        if self.engine.meta_stacker is not None:
            self.tree_explainer = shap.TreeExplainer(self.engine.meta_stacker)
        else:
            self.tree_explainer = None

    def explain_fused_assessment(
        self,
        assessment: FusedRiskAssessment,
        raw_modality_scores: np.ndarray,
    ) -> HierarchicalModalityAttribution:
        """Decompose final unified risk score into exact modality contributions."""
        raw_2d = np.asarray(raw_modality_scores, dtype=np.float64).reshape(1, -1)
        cal_2d = self.engine.calibrator.transform(raw_2d)

        # Meta-features: [cal_2d, max, mean, p4_p6, p5_p6]
        max_val = np.max(cal_2d, axis=1, keepdims=True)
        mean_val = np.mean(cal_2d, axis=1, keepdims=True)
        p4_p6_prod = (cal_2d[:, 0] * cal_2d[:, 3]).reshape(-1, 1)
        p5_p6_prod = (cal_2d[:, 1] * cal_2d[:, 3]).reshape(-1, 1)
        X_meta = np.hstack([cal_2d, max_val, mean_val, p4_p6_prod, p5_p6_prod])

        # Compute SHAP on meta-features
        if self.tree_explainer is not None:
            shap_vals = self.tree_explainer.shap_values(X_meta)
            if isinstance(shap_vals, list):
                s_meta = shap_vals[1][0] if len(shap_vals) > 1 else shap_vals[0][0]
            elif len(shap_vals.shape) == 3:
                s_meta = shap_vals[0, :, 1]
            elif len(shap_vals.shape) == 2:
                s_meta = shap_vals[0]
            else:
                s_meta = shap_vals
        else:
            s_meta = np.zeros(X_meta.shape[1], dtype=np.float64)

        # Map SHAP values back to the 7 modalities (first 7 columns)
        influences: List[ModalityInfluence] = []
        mod_names = self.engine.calibrator.MODALITIES
        total_pos_shap = sum(max(0.0, float(s_meta[i])) for i in range(len(mod_names)))
        if total_pos_shap == 0.0:
            total_pos_shap = 1.0

        for i, mod in enumerate(mod_names):
            p_cal = float(cal_2d[0, i])
            sv = float(s_meta[i])
            pts = round(float(sv * self.engine.config.scale_factor), 2)
            rel_pct = round(float(max(0.0, sv) / total_pos_shap * 100.0), 1) if sv > 0 else 0.0

            influences.append(ModalityInfluence(
                modality_name=self.MODALITY_LABELS.get(mod, mod),
                calibrated_probability=round(p_cal, 4),
                meta_stacker_shap=round(sv, 5),
                risk_point_contribution=pts,
                relative_influence_pct=rel_pct,
            ))

        # Sort by SHAP contribution
        influences = sorted(influences, key=lambda inf: inf.meta_stacker_shap, reverse=True)
        dom_mod = influences[0].modality_name if influences else "None"

        narrative = (
            f"Final Risk Score R={assessment.unified_risk_score:.0f} was primarily driven by "
            f"{dom_mod} (P={influences[0].calibrated_probability:.2f}), "
            f"with secondary support from {influences[1].modality_name if len(influences) > 1 else 'none'}."
        )

        return HierarchicalModalityAttribution(
            transaction_id=assessment.transaction_id,
            unified_risk_score=assessment.unified_risk_score,
            calibrated_probability=assessment.calibrated_probability,
            is_hard_override=assessment.is_hard_override,
            base_fusion_score=assessment.unified_risk_score,
            rule_override_score=assessment.unified_risk_score if assessment.is_hard_override else None,
            modality_influences=influences,
            dominant_risk_modality=dom_mod,
            attribution_narrative=narrative,
        )
