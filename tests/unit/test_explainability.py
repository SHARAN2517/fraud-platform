"""Unit tests for Phase 9 Explainability, TreeSHAP identity, and Reason Codes."""

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.explain.config import ExplanationConfig, TreeSHAPConfig
from src.explain.dossier import TransactionDossier
from src.explain.graph_attribution import GraphRelationalExplainer
from src.explain.modality_attribution import ModalityAttributionExplainer
from src.explain.reason_codes import ReasonCodeEngine
from src.explain.sequence_attribution import BehavioralSequenceExplainer
from src.explain.tree_shap import TreeSHAPExplainer
from src.fusion.calibration import MultiSignalCalibrator
from src.fusion.engine import FusedRiskAssessment, RiskFusionEngine
from src.graph.temporal_graph import TemporalGraph


def test_treeshap_mathematical_additivity_identity():
    """Verify that sum of SHAP values equals model prediction minus expected value within tolerance."""
    np.random.seed(42)
    X = pd.DataFrame({
        "amount": np.random.uniform(10, 500, 100),
        "velocity_1h": np.random.poisson(2, 100),
        "device_age_days": np.random.uniform(1, 300, 100),
    })
    y = ((X["amount"] > 250) & (X["velocity_1h"] > 3)).astype(int)

    model = XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)

    explainer = TreeSHAPExplainer(model, list(X.columns), TreeSHAPConfig())
    explanation = explainer.explain_instance(X.iloc[0])

    # Must satisfy SHAP additivity identity
    assert explanation.is_identity_valid
    assert explanation.shap_residual <= 1e-4
    assert len(explanation.all_attributions) == 3


def test_behavioral_sequence_point_in_time_guard(tmp_path):
    """Verify behavioral explainer enforces strict causal slicing without future lookahead."""
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    t_past = datetime(2025, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
    t_future = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    sql_dir = tmp_path / "sql"
    sql_dir.mkdir(parents=True)

    events_df = pd.DataFrame([
        {"event_id": "EV-1", "account_id": "ACC-1", "event_type": "LOGIN_FAILED", "timestamp": str(t_past)},
        {"event_id": "EV-2", "account_id": "ACC-1", "event_type": "PASSWORD_RESET", "timestamp": str(t_future)},
    ])
    events_df.to_csv(sql_dir / "events.csv", index=False)

    explainer = BehavioralSequenceExplainer(tmp_path)
    exp = explainer.explain_account_sequence("ACC-1", "TXN-1", t0, behavioral_score=0.75)

    assert exp.is_point_in_time_valid
    assert exp.total_events_observed == 1  # Only past event included
    assert exp.top_contributing_events[0].event_type == "LOGIN_FAILED"


def test_graph_attribution_benign_vs_suspicious_sharing():
    """Verify graph explainer correctly differentiates benign 2-person sharing from suspicious clusters."""
    t0 = datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    graph = TemporalGraph()

    # Benign household: 2 accounts sharing residential address
    graph.add_node("ACC-A", "Account", first_seen=t0)
    graph.add_node("ACC-B", "Account", first_seen=t0)
    graph.add_node("ADDR-HOME", "Address", first_seen=t0, properties={"is_freight_forwarder_flag": False})
    graph.add_edge("ACC-A", "Account", "ASSOCIATED_ADDRESS", "ADDR-HOME", "Address", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-B", "Account", "ASSOCIATED_ADDRESS", "ADDR-HOME", "Address", first_seen=t0, last_seen=t0)

    # Suspicious ring: 3 accounts on emulator device
    graph.add_node("ACC-C", "Account", first_seen=t0)
    graph.add_node("ACC-D", "Account", first_seen=t0)
    graph.add_node("ACC-E", "Account", first_seen=t0)
    graph.add_node("DEV-EMU", "Device", first_seen=t0, properties={"is_emulator_flag": True})
    graph.add_edge("ACC-C", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-D", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)
    graph.add_edge("ACC-E", "Account", "USED_DEVICE", "DEV-EMU", "Device", first_seen=t0, last_seen=t0)

    explainer = GraphRelationalExplainer(graph)

    # Explain benign account A
    exp_a = explainer.explain_transaction_graph("ACC-A", "TXN-A", t0, graph_score=0.20)
    assert not exp_a.is_fraud_ring_suspected
    assert exp_a.shared_entities[0].sharing_classification == "BENIGN_SHARED_ENTITY"

    # Explain fraud ring account C
    exp_c = explainer.explain_transaction_graph("ACC-C", "TXN-C", t0, graph_score=0.85)
    assert exp_c.is_fraud_ring_suspected
    assert exp_c.shared_entities[0].sharing_classification == "SUSPICIOUS_SHARED_ENTITY"


def test_deterministic_reason_codes_fidelity():
    """Verify that generated reason codes link deterministically to evidence inputs."""
    engine = ReasonCodeEngine()
    codes = engine.generate_reason_codes(
        risk_score=850.0,
        p4_shap_top_features=["amount_zscore", "velocity_1h"],
        p5_events_summary=["LOGIN_FAILED observed 0.5h prior to transaction"],
        p6_shared_entities=["Device"],
        rule_triggers=["RULE_HARD_BLOCK_EMULATOR_HIGH_AMOUNT"],
    )

    code_ids = [c.code_id for c in codes]
    assert "RC-RULE-006" in code_ids  # Emulator rule
    assert "RC-GRAPH-004" in code_ids  # Shared device
    assert "RC-BEHAV-003" in code_ids  # Failed login
    assert "RC-TXN-001" in code_ids    # Amount anomaly


def test_counterfactual_explanation_stability():
    """Verify explanation stability: small continuous changes preserve primary explanation drivers."""
    engine = ReasonCodeEngine()

    codes_a = engine.generate_reason_codes(
        risk_score=820.0,
        p4_shap_top_features=["velocity_1h", "amount_zscore"],
        p5_events_summary=["LOGIN_FAILED observed 0.2h prior"],
        p6_shared_entities=["Device"],
        rule_triggers=[],
    )

    codes_b = engine.generate_reason_codes(
        risk_score=830.0,
        p4_shap_top_features=["velocity_1h", "amount_zscore"],
        p5_events_summary=["LOGIN_FAILED observed 0.3h prior"],
        p6_shared_entities=["Device"],
        rule_triggers=[],
    )

    # Identical top reason code categories
    assert [c.code_id for c in codes_a] == [c.code_id for c in codes_b]
