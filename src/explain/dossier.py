"""Unified Transaction Dossier combining multi-signal evidence, SHAP, and reason codes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.explain.graph_attribution import GraphSubgraphExplanation
from src.explain.modality_attribution import HierarchicalModalityAttribution
from src.explain.reason_codes import StructuredReasonCode
from src.explain.sequence_attribution import BehavioralSequenceExplanation
from src.explain.tree_shap import TreeSHAPExplanation


@dataclass
class ExplanationValidationReport:
    """Mathematical and temporal validity audit of the explanation."""
    tree_shap_residual: float
    is_shap_identity_valid: bool
    is_point_in_time_valid: bool
    is_evidence_consistent: bool


@dataclass
class TransactionDossier:
    """Comprehensive, self-contained fraud investigation dossier for a single transaction."""
    transaction_id: str
    account_id: str
    timestamp: str
    amount: float
    unified_risk_score: float
    decision_action: str
    is_hard_override: bool
    # Modality level
    modality_scores: Dict[str, float]
    modality_attribution: HierarchicalModalityAttribution
    # Specific modality explanations
    transaction_attribution: TreeSHAPExplanation
    behavioral_attribution: BehavioralSequenceExplanation
    graph_attribution: GraphSubgraphExplanation
    # Rules & Reason codes
    triggered_rules: List[str]
    reason_codes: List[StructuredReasonCode]
    analyst_narrative: str
    # Audit & validity
    explanation_validation: ExplanationValidationReport

    def to_dict(self) -> Dict[str, Any]:
        """Convert dossier to nested dictionary."""
        return asdict(self)

    def to_json(self, output_path: str | Path) -> Path:
        """Export dossier as structured JSON document."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out

    def to_markdown(self, output_path: str | Path) -> Path:
        """Export human-readable investigation dossier formatted for fraud analysts."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Fraud Investigation Dossier — {self.transaction_id}",
            "",
            "## 1. Executive Decision Summary",
            f"- **Transaction ID**: `{self.transaction_id}`",
            f"- **Account ID**: `{self.account_id}`",
            f"- **Timestamp**: `{self.timestamp}`",
            f"- **Amount**: `${self.amount:.2f}`",
            f"- **Unified Risk Score**: **{self.unified_risk_score:.0f} / 1000**",
            f"- **Policy Action**: `{self.decision_action}`",
            f"- **Hard Override Triggered**: `{self.is_hard_override}`",
            "",
            "### Analyst Narrative",
            f"> {self.analyst_narrative}",
            "",
            "## 2. Standardized Reason Codes",
        ]

        for code in self.reason_codes:
            lines.append(f"- **`{code.code_id}` [{code.category}]**: {code.short_description}")
            lines.append(f"  - *Rationale*: {code.detailed_rationale}")
            lines.append(f"  - *Evidence Source*: {code.evidence_source}")

        lines.extend([
            "",
            "## 3. Multi-Signal Modality Decomposition",
            "| Modality | Calibrated Prob | Meta-Stacker SHAP | Risk Points | Relative Influence |",
            "|---|---|---|---|---|",
        ])

        for inf in self.modality_attribution.modality_influences:
            lines.append(
                f"| {inf.modality_name} | {inf.calibrated_probability:.4f} | "
                f"{inf.meta_stacker_shap:+.4f} | {inf.risk_point_contribution:+.1f} | "
                f"{inf.relative_influence_pct:.1f}% |"
            )

        lines.extend([
            "",
            "## 4. Top Transaction Feature Drivers (TreeSHAP)",
            "### Risk Increasing Factors (+)",
            "| Feature | Value | SHAP Value |",
            "|---|---|---|",
        ])

        for feat in self.transaction_attribution.top_positive_features:
            lines.append(f"| `{feat.feature_name}` | {feat.feature_value:.4f} | `+{feat.shap_value:.4f}` |")

        lines.extend([
            "",
            "### Risk Suppressing Factors (-)",
            "| Feature | Value | SHAP Value |",
            "|---|---|---|",
        ])

        for feat in self.transaction_attribution.top_negative_features:
            lines.append(f"| `{feat.feature_name}` | {feat.feature_value:.4f} | `{feat.shap_value:.4f}` |")

        lines.extend([
            "",
            "## 5. Behavioral Timeline & Graph Infrastructure",
            f"- **Observed Pre-Txn Events**: {self.behavioral_attribution.total_events_observed}",
            f"- **Graph Shared Entities**: {self.graph_attribution.total_shared_entities}",
            f"- **Connected Component Size**: {self.graph_attribution.connected_component_size}",
            f"- **Graph Context**: {self.graph_attribution.graph_narrative}",
            "",
            "## 6. Explanation Mathematical Audit",
            f"- **TreeSHAP Residual**: `{self.explanation_validation.tree_shap_residual:.6f}` (Valid: `{self.explanation_validation.is_shap_identity_valid}`)",
            f"- **Point-in-Time Causal Guard**: `{self.explanation_validation.is_point_in_time_valid}`",
            f"- **Evidence Grounded**: `{self.explanation_validation.is_evidence_consistent}`",
        ])

        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return out
