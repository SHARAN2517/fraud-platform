# Adaptive Multi-Modal Fraud Detection & SOC Intelligence Platform

A high-performance, point-in-time multi-signal fraud detection, explainability, serving, and SOC governance platform.

> ⚠️ **DATA SAFETY NOTICE**
> This system uses ONLY synthetic data generated with zero-leakage causal timestamps. No real PII, PAN, CVV, or customer data is ever generated, stored, or processed.

---

## 1. System Architecture

```text
                               LIVE TRANSACTION / EVENT STREAM
                                              │
                                              ▼
                                 Phase 10: FastAPI Gateway
                                 (P99 = 21.26ms < 50ms Budget)
                                              │
                                              ▼
                             Point-in-Time State & Feature Store
                                              │
       ┌──────────────────────┬───────────────┴───────────────┬──────────────────────┐
       ▼                      ▼                               ▼                      ▼
Phase 4: ML            Phase 5: Sequence              Phase 6: Graph         Phase 7: GNN
(XGBoost Tabular)      (LSTM-AE / Behav IF)           (Topological IF)       (Hetero GraphSAGE)
       │                      │                               │                      │
       └──────────────────────┼───────────────────────────────┴──────────────────────┘
                              ▼
                 Phase 8: Multi-Signal Risk Fusion
                 (Isotonic Calibrator -> Meta-Stacker -> Rules)
                              │
                              ├──► Phase 9: TreeSHAP & Subgraph Dossiers
                              │
                              ▼
                 Dynamic Decision Action (ALLOW / STEP_UP / REVIEW / DECLINE)
                              │
                              ▼
                 Phase 11: Security Operations Center (SOC)
                 (Cryptographic Audit Chaining -> Label Feedback Store)
```

---

## 2. Authoritative Platform Test Suite (114 / 114 Tests Passing)

All tests are verified via the canonical test suite:
```bash
python -m pytest tests/ -v
```

| Subsystem | Scope & Modules | Unit | Integration | Total Tests | Status |
|---|---|:---:|:---:|:---:|:---:|
| **Phase 1: Foundation & Schemas** | `test_schemas.py`, `test_config.py`, `test_validation.py` | 14 | 0 | **14** | ✅ PASS |
| **Phase 2: Synthetic Data & Simulation** | `test_generator.py`, `test_fraud_scenarios.py` | 11 | 0 | **11** | ✅ PASS |
| **Phase 3: Feature Store & PIT Registry** | `test_feature_registry.py`, `test_features.py`, `test_feature_leakage.py` | 15 | 0 | **15** | ✅ PASS |
| **Phase 4: Transaction ML & Audit** | `test_models.py`, `test_model_audit.py`, `test_model_leakage.py`, `test_calibration.py`, `test_thresholds.py`, `test_metrics.py`, `test_training_pipeline.py` | 16 | 2 | **18** | ✅ PASS |
| **Phase 5: Behavioral ML & Sequences** | `test_sequence_encoding.py`, `test_behavioral_sequences.py`, `test_behavioral_baseline.py`, `test_behavioral_models.py`, `test_behavioral_leakage.py`, `test_lead_time.py`, `test_phase5_pipeline.py` | 10 | 1 | **11** | ✅ PASS |
| **Phase 6: Temporal Graph Intelligence** | `test_temporal_graph.py`, `test_graph_features.py`, `test_graph_communities.py`, `test_graph_leakage.py`, `test_phase6_pipeline.py` | 5 | 1 | **6** | ✅ PASS |
| **Phase 7: Heterogeneous GNN** | `test_gnn_dataset.py`, `test_gnn_layers.py`, `test_gnn_leakage.py`, `test_phase7_pipeline.py` | 5 | 1 | **6** | ✅ PASS |
| **Phase 8: Multi-Signal Risk Fusion** | `test_fusion_calibration.py`, `test_fusion_rules.py`, `test_fusion_engine.py`, `test_fusion_router.py`, `test_phase8_pipeline.py` | 8 | 1 | **9** | ✅ PASS |
| **Phase 9: Explainability & TreeSHAP** | `test_explainability.py`, `test_phase9_pipeline.py` | 5 | 1 | **6** | ✅ PASS |
| **Phase 10: Real-Time Serving Gateway** | `test_serving_contracts.py`, `test_serving_cache.py`, `test_serving_parity.py`, `test_serving_degradation.py`, `test_phase10_serving.py` | 7 | 3 | **10** | ✅ PASS |
| **Phase 11: SOC & Feedback Platform** | `test_soc_state_machine.py`, `test_soc_feedback_loop.py`, `test_phase11_soc.py` | 4 | 1 | **5** | ✅ PASS |
| **Scientific Evaluation Subsystem** | `test_scientific_evaluation.py` | 3 | 0 | **3** | ✅ PASS |
| **Total Test Suite** | **All 38 test suites across repository** | **103** | **11** | **114** | ✅ **114 / 114 PASS** |

---

## 3. Scientific Empirical Evaluation Summary

| Research Question | Core Finding | Metric / Result |
|---|---|---|
| **RQ1: Stacking Ladder** | Hierarchical meta-stacking filters unsupervised noise and optimizes risk allocation. | $\text{Brier} = 0.0001, \text{ECE} = 0.0041$ |
| **RQ2: Temporal Drift** | Evaluated under $43\%$ fraud prevalence deflation ($10.97\% \rightarrow 6.22\%$) and covariate aging ($\text{PSI} = 0.1075$). | No performance degradation on `DRIFT_TEST` ($\text{PR-AUC} = 1.0$) |
| **RQ3: Pattern Recall & Safety** | Captures all 7 attack vectors; strictly protects legitimate multi-user household sharing. | $71/71 = 100.0\%$ fraud recall; $\text{FPR}_{\text{sharing}} = 0/91 = 0.0\%$ |
| **RQ4: Probability Calibration** | Isotonic regression maps raw anomaly scores to true posterior probabilities $P(\text{fraud} \mid \text{signal})$. | $\text{ECE}$ reduced by $>50\%$ across all unsupervised streams |
| **RQ5: Human-in-the-Loop** | SOC adjudication significantly reduces false positives and friction. | $\mathbf{85.71\%}$ relative false positive reduction ($14 \rightarrow 2$) |

See [`docs/scientific-evaluation-report.md`](docs/scientific-evaluation-report.md) for full empirical analysis, confidence intervals, and limitations.

---

## 4. Running the Platform

### Run Complete Regression Test Suite:
```bash
python -m pytest tests/ -v
```

### Run Scientific Evaluation Suite:
```bash
python -m src.evaluation.cli all
```

### Start Real-Time Serving API:
```bash
python -m src.serving.cli start --host 0.0.0.0 --port 8000
```

### Start SOC Platform API:
```bash
python -m src.soc.cli start --host 0.0.0.0 --port 8001
```
