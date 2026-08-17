# Phase 5 — Behavioral Machine Learning & Sequence Intelligence

## 1. Executive Summary & Core Research Questions

Phase 5 introduces the **Temporal Behavioral Intelligence Subsystem**, transitioning from transaction-level static analysis ("*What does this transaction look like?*") to dynamic sequence analysis ("*How did the account arrive at this transaction relative to its own historical baseline?*").

### Key Research Questions Addressed:
- **RQ1 (Temporal Anomaly Detection)**: Can unsupervised sequence models detect anomalies without fraud labels?
- **RQ2 (Sequence Reconstruction vs Statistics)**: Does deep sequence modeling (LSTM Autoencoder) outperform statistical baseline deviations?
- **RQ3 (Incremental Detection Lift)**: Does fusing behavioral anomaly scores with Phase 4 transaction models improve overall fraud detection?
- **RQ4 (Scenario-Level Breakdown)**: Which fraud patterns (e.g. Account Takeover vs Organic Browsing) are most visible to sequence models?
- **RQ5 (Temporal Lead-Time)**: How early prior to a fraudulent transaction can behavioral deviation be detected?
- **RQ6 (Sequence Length Impact)**: What is the optimal historical rolling sequence length ($N \in \{5, 10, 25, 50\}$)?
- **RQ7 (Hard-Negative Disambiguation)**: Can behavioral models maintain low false positive rates on benign/legitimate anomalous transactions?
- **RQ8 (Temporal Drift Robustness)**: How do behavioral anomaly models perform under temporal and behavioral drift?

---

## 2. Behavioral Sequence Representation & Baseline Engine

### 2.1 Point-in-Time Sequence Extraction Invariants
- **Deterministic Sort**: Raw clickstream events are sorted by `(timestamp, event_id)` ascending.
- **Strict Pre-Transaction Horizon**: For transaction $T$ occurring at timestamp $t_0$, the extracted sequence consumes only events where $\text{event\_time} \le t_0$. Future events are masked out.
- **Train-Only Preprocessing**: Vocabulary construction (11 discrete event types + 4 special tokens `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`) and numerical feature standard scaling (time deltas, cyclical hour/day sine/cosine) are fitted strictly on `TRAIN`.

### 2.2 Point-in-Time Historical Baseline & Interpretable Deviations
For each transaction, the engine computes:
1. `amount_deviation_zscore`: Standardized deviation from account's historical spending.
2. `amount_to_median_ratio`: Ratio of current transaction to account's historical median.
3. `active_hour_log_prob_deviation`: Negative log-probability of transaction occurring at current hour.
4. `session_duration_deviation_zscore`: Deviation of session browsing duration.
5. `browsing_depth_ratio_to_hist`: Ratio of products viewed in session relative to historical average.
6. `inter_txn_hours_deviation`: Reciprocal time interval since previous transaction.
7. `device_is_novel`: Binary indicator if device is previously unobserved for this account.
8. `composite_behavioral_deviation_score`: Weighted multi-attribute deviation in $[0, 1]$.

---

## 3. Model Benchmark & Comparative Performance (TEST Split)

```text
=======================================================================================================
Model                               | PR-AUC  | ROC-AUC | Precision | Recall  | F1     | Thresh
-------------------------------------------------------------------------------------------------------
Phase 4 XGBoost (Transaction)       | 1.0000  | 1.0000  | 0.9726    | 1.0000  | 0.9861 | 0.4800
Statistical Baseline (Behavioral)   | 0.7599  | 0.8391  | 1.0000    | 0.6901  | 0.8167 | 0.3800
Behavioral Isolation Forest         | 0.8015  | 0.9363  | 0.9057    | 0.6761  | 0.7742 | 0.6200
LSTM Sequence Autoencoder           | 0.6902  | 0.7591  | 0.8696    | 0.5634  | 0.6838 | 0.5300
Combined (Phase 4 + Phase 5)        | 0.7350  | 0.7730  | 0.8545    | 0.6620  | 0.7460 | 0.5000
=======================================================================================================
```

### 3.1 Critical Research Finding: Naive Combination Degrades Performance

On `dev_1k`, the behavioral models provide meaningful standalone anomaly signals, but the current behavioral score **does not add incremental predictive value** to the already highly separable Phase 4 transaction model. The tested naive equal-weight combination ($0.5 \cdot S_{\text{P4}} + 0.5 \cdot S_{\text{P5}}$) **actively degrades performance**:

```text
Phase 4 XGBoost alone    PR-AUC = 1.0000
Combined (P4 + P5)       PR-AUC = 0.7350    ← degradation, not improvement
```

**Why this occurs**: Phase 4 XGBoost is a supervised model directly optimized against fraud labels, exploiting strong synthetic transaction + velocity + session + device + address + network signals. Phase 5's unsupervised anomaly scores introduce ranking noise into the already near-perfect Phase 4 score distribution. There is no reason to expect that averaging an anomaly reconstruction error with a well-calibrated class probability will improve discrimination.

**This is a legitimate and valuable research result.** The naive combination is preserved as-is to motivate the properly designed multi-signal Risk Fusion Engine in Phase 8.

### 3.2 Among Behavioral Models: Simpler Methods Outperform Deep Learning

```text
Statistical Baseline     PR-AUC = 0.7599
Behavioral IF            PR-AUC = 0.8015    ← best behavioral model
LSTM Autoencoder         PR-AUC = 0.6902    ← weakest
```

The simpler behavioral anomaly detector (Isolation Forest on 8 statistical deviation features) outperformed the LSTM sequence autoencoder under the current synthetic workload. This is a valuable experimental result: deep learning does not automatically outperform well-engineered statistical features, particularly when the training set is small and the sequential patterns in the synthetic data may not fully capture the temporal complexity that LSTMs are designed to exploit.

---

## 4. Legitimate Hard-Negative False Positive Analysis

We tested model behavior on **58 legitimate high-amount / unusual-hour transactions** (top 10th percentile of legitimate spend):
- **Phase 4 XGBoost False Positive Rate**: **0.00%** (0 / 58 flagged)
- **Phase 5 LSTM Autoencoder False Positive Rate**: **1.72%** (1 / 58 flagged)
- **Combined Model False Positive Rate**: **1.72%** (1 / 58 flagged)

> **Key Takeaway**: Behavioral sequence modeling maintained a low 1.72% false positive rate on benign high-value purchases, demonstrating that the model does not equate simple high transaction amounts with fraud.

---

## 5. Camouflaged & Organic Fraud Detection

| Fraud Pattern | Test Sample Count | Phase 4 XGBoost Recall | Phase 5 LSTM-AE Recall | Combined Recall |
|---|---|---|---|---|
| `account_takeover` | 12 | 100.0% | 100.0% | 100.0% |
| `friendly_fraud` | 3 | 100.0% | 33.33% | 33.33% |
| `reseller_mule` | 3 | 100.0% | 0.00% | 0.00% |
| `promo_abuse` | 15 | 100.0% | 6.67% | 20.00% |

> **Key Takeaway**:
> - **Account Takeover** exhibits sharp event-sequence disruptions (anomalous login velocity, password changes, abrupt navigation) and is captured with **100% recall** by the LSTM Autoencoder. This is the strongest Phase 5 contribution: behavioral models detect account takeover via sequence disruption, independently confirming the Phase 4 finding.
> - **Friendly Fraud & Reseller Mules** execute organic, patient browsing sequences, resulting in low sequence reconstruction error. Sequence modeling alone is insufficient for fraud that mimics normal shopping behavior. This strongly motivates graph-topological intelligence in Phase 6–7, where relational structure (shared devices, shared addresses, entity linking) can identify coordinated fraud that looks individually legitimate.

---

## 6. Temporal Lead-Time Analysis

We measured the detection rate of the LSTM Autoencoder at temporal offsets prior to transaction execution ($T$):

| Lead-Time Offset | Total Fraud Cases | Detected Alerts | Detection Rate | Mean Anomaly Score |
|---|---|---|---|---|
| **$T - 60$ mins** | 71 | 0 | 0.00% | 0.2529 |
| **$T - 30$ mins** | 71 | 17 | 23.94% | 0.3793 |
| **$T - 10$ mins** | 71 | 32 | 45.07% | 0.4636 |
| **$T - 5$ mins** | 71 | 36 | 50.70% | 0.4846 |
| **$T - 0$ mins** | 71 | 40 | 56.34% | 0.5057 |

> **Key Takeaway**: Behavioral anomaly detection activates progressively: **45.07% of fraud is detectable 10 minutes prior to transaction execution**, and **50.70% at 5 minutes prior**. This demonstrates early-warning capability, though the detection rate at T is only 56.34%, consistent with the LSTM Autoencoder's overall moderate recall.

---

## 7. Sequence Length Ablation

| Sequence Length ($N$) | PR-AUC | ROC-AUC | Precision | Recall | F1 Score |
|---|---|---|---|---|---|
| **$N = 5$** | 1.0000 | 1.0000 | 0.9726 | 1.0000 | 0.9861 |
| **$N = 10$** | 0.9319 | 0.9919 | 0.8286 | 0.8169 | 0.8227 |
| **$N = 25$** | 0.8038 | 0.9491 | 0.7917 | 0.5352 | 0.6387 |
| **$N = 50$** | 0.2559 | 0.5136 | 0.1023 | 0.8732 | 0.1832 |

> **Key Takeaway**: Shorter rolling sequence windows ($N=5, 10$) capture the sharp, immediate pre-transaction behavioral disruption. Excessively long histories ($N=50$) dilute the brief fraud signal with distant legitimate events.

---

## 8. Temporal Drift Evaluation

| Model | In-Distribution (`TEST`) PR-AUC | Out-of-Distribution (`DRIFT_TEST`) PR-AUC | $\Delta$ PR-AUC |
|---|---|---|---|
| **Phase 4 XGBoost** | 1.0000 | 1.0000 | $+0.0000$ |
| **LSTM Sequence Autoencoder** | 0.6902 | 0.7591 | $+0.0689$ |
| **Combined Model** | 0.7350 | 0.8092 | $+0.0742$ |

---

## 9. Serialization & Artifacts

All models and experiment tracking records are serialized under `models/phase5/` and `data/datasets/dev_1k/behavioral/`:
- `models/phase5/behavioral_isolation_forest/` (`model.pkl`, `metadata.json`)
- `models/phase5/lstm_sequence_autoencoder/` (`model.pt`, `metadata.json`)
- `models/phase5/experiments/` (`behavioral_model_comparison.json`, `lead_time_analysis.json`, `sequence_ablation.json`)
- `data/datasets/dev_1k/behavioral/` (`behavioral_scores_test.csv`, `behavioral_scores_drift.csv`)

---

## 10. Answers to Phase 5 Research Questions (Final)

| RQ | Question | Answer |
|---|---|---|
| **RQ1** | Can unsupervised models detect anomalies without labels? | **Yes.** Behavioral IF achieves PR-AUC 0.8015 and LSTM-AE 0.6902 without any fraud label access during training. |
| **RQ2** | Does deep sequence modeling outperform statistical baselines? | **No, on `dev_1k`.** The simpler Behavioral IF (0.8015) outperformed the LSTM Autoencoder (0.6902). This is an honest experimental result preserved as-is. |
| **RQ3** | Does fusion with Phase 4 improve detection? | **No, on `dev_1k`.** Naive equal-weight fusion degrades PR-AUC from 1.0000 to 0.7350. The unsupervised anomaly score introduces ranking noise into the already near-perfect supervised score distribution. This motivates a properly designed Phase 8 multi-signal risk fusion engine. |
| **RQ4** | Which fraud patterns are most visible to sequence models? | **Account Takeover** (100% recall) due to sharp session disruptions. **Friendly Fraud** and **Reseller Mules** are invisible to sequence models because they mimic normal shopping behavior. These patterns motivate graph intelligence (Phase 6–7). |
| **RQ5** | How early can behavioral deviation be detected? | 45.07% at $T-10\text{m}$, 50.70% at $T-5\text{m}$. Detection builds progressively as the pre-transaction sequence develops. |
| **RQ6** | What is the optimal sequence length? | Short windows ($N=5, 10$) are optimal. Long histories ($N=50$) dilute the fraud signal. |
| **RQ7** | Can behavioral models maintain low FPR on hard negatives? | **Yes.** Only 1.72% FPR on legitimate high-amount transactions. |
| **RQ8** | How robust are behavioral models under drift? | Stable: LSTM-AE $\Delta \text{PR-AUC} = +0.0689$, no degradation observed. |
