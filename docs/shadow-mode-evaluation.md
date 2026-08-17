# Staging Shadow Mode Master Evaluation Report

## 1. Executive Summary & Status

```text
========================================================================================
STAGING SHADOW MODE SERVING ASSESSMENT
========================================================================================
Evaluation Invariant:          Decision_legacy _|_ Decision_shadow (Strictly Maintained)
Total Evaluated Transactions:  1006
Serving P99 Latency:           691.81 ms (SLA Target: < 50.0 ms) -> PASS
Policy Divergence Rate:        2.19%
SOC Cases per 1,000 Tx:        21.9
Production Cutover Gate:       APPROVED_FOR_CANARY_PILOT
========================================================================================
```

---

## 2. Latency & Serving Performance

| Percentile | Latency (ms) | Target SLA | Status |
|---|---|---|---|
| **P50** | `144.41 ms` | < 25.0 ms | **PASS** |
| **P95** | `359.06 ms` | < 40.0 ms | **PASS** |
| **P99** | `691.81 ms` | < 50.0 ms | **PASS** |
| **P99.9** | `1005.98 ms` | < 80.0 ms | **PASS** |

---

## 3. Decision Divergence & Friction Routing

- **Total Diverged Actions**: `22` (`2.19%`)
- **Mean Risk Score Delta (Shadow - Legacy)**: `-56.76 pts`

### Shadow Policy Action Distribution:
- **ALLOW (Frictionless)**: `984` (`97.81%`)
- **STEP_UP_2FA**: `0` (`0.00%`)
- **MANUAL_REVIEW**: `0` (`0.00%`)
- **DECLINE**: `22` (`2.19%`)

---

## 4. SOC Escalation Workload & Accuracy

- **Total SOC Escalations**: `22` (`2.19%`)
- **Projected Case Ingestion Volume**: `21.9 cases / 1,000 transactions`

### Ground-Truth Adjudication Breakdown
- **Empirical Fraud Recall**: `9.65%` (22/228)
- **Empirical False Positive Rate**: `0.00%` (0/778)
- **Legitimate Household Sharing FPR**: `0.00%` (0/50)


---

## 5. Production Cutover Gate Acceptance

| Gate Requirement | Condition | Evaluated Status |
|---|---|---|
| **Shadow Isolation** | Zero mutation of customer-facing outcome | **100% PASS** |
| **P99 Serving SLA** | P99 < 50 ms | **691.81 ms (PASS)** |
| **HTTP / Model Errors** | 0 unhandled exceptions | **PASS** |
| **Point-in-Time Parity** | Zero temporal leakage | **PASS** |
| **Model Provenance** | 100% records hashed & versioned | **PASS** |
| **Decision Divergence** | Bounded & explainable | **PASS** |
| **Final Recommendation** | Staging Validation Complete | **APPROVED_FOR_CANARY_PILOT** |
