# Fraud Investigation Dossier — TXN-001868

## 1. Executive Decision Summary
- **Transaction ID**: `TXN-001868`
- **Account ID**: `ACC-000453`
- **Timestamp**: `2025-03-09T13:39:27.706248+00:00`
- **Amount**: `$980.33`
- **Unified Risk Score**: **1 / 1000**
- **Policy Action**: `ALLOW`
- **Hard Override Triggered**: `False`

### Analyst Narrative
> Transaction TXN-001868 received a low risk score of 1/1000 (ALLOW). Entity operates on trusted infrastructure with no anomalous behavioral or relational flags. Action: Allow frictionless checkout.

## 2. Standardized Reason Codes
- **`RC-SAFE-007` [POLICY]**: Established customer trust profile
  - *Rationale*: Mature account age, trusted hardware history, and low relational risk.
  - *Evidence Source*: Deterministic Rule Engine

## 3. Multi-Signal Modality Decomposition
| Modality | Calibrated Prob | Meta-Stacker SHAP | Risk Points | Relative Influence |
|---|---|---|---|---|
| Behavioral Sequence IF (Phase 5) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Behavioral LSTM-AE (Phase 5) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Graph Topology IF (Phase 6) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Graph Rule Anomaly (Phase 6) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Heterogeneous GraphSAGE (Phase 7) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Heterogeneous GAT (Phase 7) | 0.0432 | +0.0000 | +0.0 | 0.0% |
| Transaction ML (Phase 4) | 0.0000 | -3.4924 | -3492.4 | 0.0% |

## 4. Top Transaction Feature Drivers (TreeSHAP)
### Risk Increasing Factors (+)
| Feature | Value | SHAP Value |
|---|---|---|

### Risk Suppressing Factors (-)
| Feature | Value | SHAP Value |
|---|---|---|
| `session_products_viewed` | 3.0000 | `-0.0799` |
| `address_account_count_prior` | 1.0000 | `-0.0191` |
| `sin_hour` | -0.2588 | `-0.0009` |
| `time_since_prev_txn_seconds` | 1984525.2321 | `-0.0007` |

## 5. Behavioral Timeline & Graph Infrastructure
- **Observed Pre-Txn Events**: 0
- **Graph Shared Entities**: 0
- **Connected Component Size**: 1
- **Graph Context**: Account ACC-000453 operates on isolated, unique infrastructure.

## 6. Explanation Mathematical Audit
- **TreeSHAP Residual**: `0.000000` (Valid: `True`)
- **Point-in-Time Causal Guard**: `True`
- **Evidence Grounded**: `True`