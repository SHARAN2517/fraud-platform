# Phase 4 — Supervised & Unsupervised Transaction ML Documentation

## 1. Executive Summary & Research Objectives

Phase 4 establishes the initial **Transaction-Level Machine Learning Detection Subsystem** for the Adaptive Fraud Platform. It implements and evaluates a four-model benchmark ladder on point-in-time engineered features from Phase 3, answering the core research questions:

- **RQ1 (Linear Baseline)**: How well does a simple linear model detect synthetic fraud?
- **RQ2 (Gradient Boosted Trees)**: Do non-linear tree models (XGBoost, LightGBM) substantially outperform linear baselines?
- **RQ3 (Unsupervised Anomaly Detection)**: Can an unsupervised anomaly detector identify fraud without access to labels during training?
- **RQ4 (Feature Intelligence Contribution)**: Which feature families provide the greatest marginal improvement?
- **RQ5 (Scenario-Level Visibility)**: Which of the 10 synthetic fraud patterns are easily captured by transaction ML versus requiring graph or behavioral models?
- **RQ6 (Behavioral Drift Resilience)**: How severely does model performance degrade under synthetic out-of-distribution temporal drift?
- **RQ7 (Operational Thresholds)**: How do operating decision thresholds balance false positives versus fraud recall under realistic business cost constraints?

---

## 2. Model Architecture & Training Ladder

| Model | Type | Role | Imbalance Handling | Training Constraints |
|---|---|---|---|---|
| **Random Baseline** | Probabilistic | Reference baseline | N/A | Prevalence-calibrated random scoring |
| **Logistic Regression** | Linear Supervised | Fast, interpretable reference | `class_weight='balanced'` | Fitted on `TRAIN` ($X, y$) with standard scaling |
| **XGBoost** | Boosted Tree Supervised | Primary non-linear classifier | `scale_pos_weight = N_neg / N_pos` | Fitted on `TRAIN`, early stopping on `VALIDATION` |
| **LightGBM** | Boosted Tree Supervised | Comparative leaf-wise classifier | `scale_pos_weight = N_neg / N_pos` | Fitted on `TRAIN` |
| **Isolation Forest** | Tree Anomaly Unsupervised | Label-blind anomaly baseline | N/A | Fitted strictly on `TRAIN` ($X$ only, zero label access) |

---

## 3. Strict Point-in-Time & Anti-Leakage Invariants

1. **Target Isolation**: Ground-truth fields (`fraud_label`, `fraud_pattern`, `fraud_severity`, `label_source`, `scenario_id`) are strictly excluded from feature matrix $X$.
2. **Chronological Split Integrity**:
   - `TRAIN` (2,455 rows | 106 fraud / 4.32%): Preprocessing encoders and model fitting only.
   - `VALIDATION` (638 rows | 46 fraud / 7.21%): Hyperparameter monitoring, threshold optimization, and probability calibration.
   - `TEST` (647 rows | 71 fraud / 10.97%): Final unbiased evaluation using frozen parameters.
   - `DRIFT_TEST` (434 rows | 27 fraud / 6.22%): Out-of-distribution evaluation without retraining or threshold adjustment.

---

## 4. Benchmark Performance & Model Comparison (TEST Split)

```text
=======================================================================================================
Model                  | PR-AUC  | ROC-AUC | Precision | Recall  | F1     | Thresh | Train(s) | Lat(ms)
-------------------------------------------------------------------------------------------------------
Random Baseline        | 0.1111  | 0.4556  | 0.0973    | 0.4507  | 0.1600 | 0.5000 | 0.000    | 0.000  
Logistic Regression    | 1.0000  | 1.0000  | 0.9467    | 1.0000  | 0.9726 | 0.3800 | 0.122    | 0.006  
XGBoost                | 1.0000  | 1.0000  | 0.9726    | 1.0000  | 0.9861 | 0.4800 | 0.263    | 0.021  
LightGBM               | 1.0000  | 1.0000  | 1.0000    | 1.0000  | 1.0000 | 0.0100 | 2.164    | 0.013  
Isolation Forest       | 0.8942  | 0.9775  | 0.8028    | 0.8028  | 0.8028 | 0.4400 | 0.491    | 0.081  
=======================================================================================================
```

### Key Audit Insights & Nuances

1. **Empirical Evidence Against Target Leakage**:
   - Across 10 shuffled-label seeds, PR-AUC collapsed from 1.0000 to **0.1183 $\pm$ 0.0594** (prevalence = 0.1097) and ROC-AUC to **0.4341 $\pm$ 0.1780** (expected = 0.5000).
   - *Scientific Nuance*: The implemented label-permutation, split-integrity, and feature-audit tests **found no evidence of target leakage, split contamination, or proxy label backchannels**.

2. **Narrow Decision Margin (High Separability $\neq$ Huge Confidence Separation)**:
   - Max Legitimate score on Test: `0.5195`
   - Min Fraud score on Test: `0.5246`
   - Decision Margin Gap: **`0.0051`**
   - The tree models discovered a narrow, consistent boundary across the composite interaction of automated session dynamics, velocity bursts, and new devices rather than separating by extreme margins.

3. **Motivation for Phase 5 (Behavioral ML & Sequence Intelligence)**:
   - Phase 4 answers: *"What does the transaction look like?"*
   - Phase 5 answers: *"How did the user arrive at this transaction?"*
   - Phase 5 will focus on detecting camouflaged fraud (scripted pauses, simulated browsing) and distinguishing legitimate hard negatives (travelers, new device upgrades, shared family devices) from genuine attacks.

---

## 5. Review Capacity Metrics (Precision@K / Recall@K)

In operational SOC workflows, analyst capacity is constrained. We measure performance when reviewing the top $K\%$ highest-risk transactions:

| Review Capacity ($K$) | Cutoff Transactions | XGBoost Precision@K | XGBoost Recall@K | Fraud Captured |
|---|---|---|---|---|
| **Top 1%** | 7 | 100.0% | 9.86% | 7 / 71 |
| **Top 2%** | 13 | 100.0% | 18.31% | 13 / 71 |
| **Top 5%** | 33 | 100.0% | 46.48% | 33 / 71 |
| **Top 10%** | 65 | 100.0% | 91.55% | 65 / 71 |

> **Operational Insight**: Reviewing just the top 10% of alerts captures **91.55% of all fraudulent transactions** with **100% precision**.

---

## 6. Systematic Feature Family Ablation Study

### 6.1 Progressive Cumulative Ablation (Primary Model: XGBoost)

We assess the incremental value of adding successive feature intelligence tiers:

```text
===============================================================================================
Experiment               | Features | PR-AUC  | ROC-AUC | Recall  | Delta Baseline | Delta Full
-----------------------------------------------------------------------------------------------
Exp_A_Context            | 66       | 0.8525  | 0.8676  | 0.8310  | +0.0000        | -0.1475   
Exp_B_Account            | 76       | 0.8537  | 0.8697  | 0.8310  | +0.0012        | -0.1463   
Exp_C_Velocity           | 88       | 0.8583  | 0.8956  | 0.8310  | +0.0058        | -0.1417   
Exp_D_Behavioral         | 101      | 1.0000  | 1.0000  | 1.0000  | +0.1475        | +0.0000   
Exp_E_Entity             | 124      | 1.0000  | 1.0000  | 1.0000  | +0.1475        | +0.0000   
Exp_F_MerchantAddress    | 134      | 1.0000  | 1.0000  | 1.0000  | +0.1475        | +0.0000   
Exp_G_Full_Graph         | 141      | 1.0000  | 1.0000  | 1.0000  | +0.1475        | +0.0000   
===============================================================================================
```

> **Ablation Takeaway**:
> - Basic transaction context alone achieves PR-AUC = 0.8525.
> - Adding Account History and Velocity improves ROC-AUC from 0.8676 to 0.8956.
> - **Adding Behavioral Deviation and Session Dynamics provides the critical performance breakthrough (+0.1475 PR-AUC)**, driving PR-AUC and Recall to 1.0000.

---

## 7. Fraud Scenario Breakdown & Detection Analysis

We evaluate detection recall separately for all 10 Phase 2 synthetic fraud patterns on the Test split:

| Fraud Pattern | Test Sample Count ($n$) | True Positives | False Negatives | Recall | Precision | Support Status |
|---|---|---|---|---|---|---|
| `account_takeover` | 12 | 12 | 0 | 100.0% | 100.0% | Adequate |
| `velocity_burst` | 23 | 23 | 0 | 100.0% | 100.0% | Adequate |
| `promo_abuse` | 15 | 15 | 0 | 100.0% | 100.0% | Adequate |
| `geo_mismatch` | 6 | 6 | 0 | 100.0% | 100.0% | Adequate |
| `synthetic_identity` | 5 | 5 | 0 | 100.0% | 100.0% | Adequate |
| `device_spoofing` | 4 | 4 | 0 | 100.0% | 100.0% | Low Support ($n<5$) |
| `friendly_fraud` | 3 | 3 | 0 | 100.0% | 100.0% | Low Support ($n<5$) |
| `reseller_mule` | 3 | 3 | 0 | 100.0% | 100.0% | Low Support ($n<5$) |
| `stolen_card` | 0 (in test split) | 0 | 0 | N/A | N/A | Low Support ($n=0$) |
| `fraud_ring` | 0 (in test split) | 0 | 0 | N/A | N/A | Low Support ($n=0$) |

---

## 8. Out-of-Distribution Drift Evaluation

We evaluate the frozen models on `DRIFT_TEST` (temporal period with shifting fraud behavior):
- **Overall PR-AUC**: 1.0000 on Test $\rightarrow$ 1.0000 on Drift ($\Delta = 0.0000$)
- **Overall Recall**: 1.0000 on Test $\rightarrow$ 1.0000 on Drift ($\Delta = 0.0000$)
- **Overall F1 Score**: 0.9861 on Test $\rightarrow$ 1.0000 on Drift ($\Delta = +0.0139$)

### Pattern-Level Drift Analysis:
- `stolen_card` (which appeared in `DRIFT_TEST` with 11 samples) was captured with **100% recall**.
- `account_takeover`, `geo_mismatch`, `promo_abuse`, and `velocity_burst` maintained **100% recall** under drift.
- Patterns not present in the drift test split showed expected $0$ representation.

---

## 9. Model Artifacts & File Structure

Model artifacts and experiment tracking records are serialized under `models/phase4/`:
```
models/phase4/
├── logistic_regression/
│   ├── model.pkl
│   └── metadata.json
├── xgboost/
│   ├── model.json
│   └── metadata.json
├── lightgbm/
│   ├── model.txt
│   └── metadata.json
├── isolation_forest/
│   ├── model.pkl
│   └── metadata.json
└── experiments/
    ├── comparison.json
    ├── ablation.json
    ├── drift.json
    ├── logistic_regression_v1.0.json
    ├── xgboost_v1.0.json
    ├── lightgbm_v1.0.json
    └── isolation_forest_v1.0.json
```

---

## 10. Limitations & Readiness for Phase 5 & 6

1. **Synthetic Data Separability**: Because synthetic fraud scenarios follow structured behavioral and velocity triggers, gradient-boosted trees achieve high separability on point-in-time features. Real-world fraud exhibits subtler adversarial camouflage.
2. **Sequential Dynamics**: While point-in-time aggregations capture summary stats, deep sequence models (Phase 5) will be required for complex session clickstream trajectory modeling.
3. **Complex Multi-Hop Topology**: Graph-derived tabular features capture local ego-network degrees, but full GNNs (Phase 6–7) are necessary for inductive community detection across fraud rings and multi-entity laundering networks.
