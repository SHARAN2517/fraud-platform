# Phase 11 — Security Operations Center (SOC) & Human-in-the-Loop Platform

## 1. Executive Summary & Human-in-the-Loop Architecture

Phase 11 introduces the **Security Operations Center (SOC) & Human-in-the-Loop Platform** (`src/soc/`), providing a governed investigation workflow for transactions routed to `MANUAL_REVIEW` and `DECLINE`, empowering fraud analysts with 4-panel interactive dossiers, and closing the machine learning loop through **auditable label feedback and model retraining governance**.

```text
               Phase 10 Real-Time Serving / Phase 8 Decision Router
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼ (Decision = MANUAL_REVIEW)                    ▼ (Decision = DECLINE)
       ┌───────────────────┐                           ┌───────────────────┐
       │ Ingestion into    │                           │ Immutable Audit   │
       │ SOC Case Queue    │                           │ Stream Storage    │
       └─────────┬─────────┘                           └───────────────────┘
                 │
                 ▼
       ┌────────────────────────────────────────────────────────┐
       │ Case Management State Machine                          │
       │ QUEUED ──► ASSIGNED ──► INVESTIGATING ──► RESOLVED     │
       └─────────┬──────────────────────────────────────────────┘
                 │
                 ▼
       ┌────────────────────────────────────────────────────────┐
       │ 4-Panel Analyst Workbench                              │
       │ • Panel A: Risk Score & Decision Breakdown             │
       │ • Panel B: Phase 9 Attribution (TreeSHAP & Codes)      │
       │ • Panel C: Behavioral Timeline & Pre-Txn Auth          │
       │ • Panel D: Relational Graph Ego-Network & Entities     │
       └─────────┬──────────────────────────────────────────────┘
                 │
                 ▼
       ┌────────────────────────────────────────────────────────┐
       │ Analyst Disposition & Feedback Engine                  │
       │ • Confirmed Fraud / False Positive Determination       │
       │ • Append-Only Ground Truth Storage (data/feedback/)    │
       │ • Model-Analyst Agreement & Override Rate Tracking     │
       │ • Model Drift / Offline Retraining Recommendations     │
       └────────────────────────────────────────────────────────┘
```

---

## 2. Centralized State Machine & Audit Chaining

### Allowed Lifecycle Transitions:

```text
QUEUED
  │
  ├──► ASSIGNED
  │       │
  │       ▼
  │  INVESTIGATING
  │       │
  │       ├──► PENDING_INFORMATION
  │       │
  │       ├──► ESCALATED
  │       │
  │       └──► RESOLVED (CONFIRMED_FRAUD, FALSE_POSITIVE, BENIGN_SHARED_ENTITY, ESCALATED)
  │
  └──► CANCELLED
```

### Tamper-Evident SHA-256 Chaining:

Every state transition generates an immutable `CaseAuditEvent` linked cryptographically to the prior event hash:

$$H_k = \text{SHA-256}\left(H_{k-1} \parallel \text{event\_id} \parallel \text{case\_id} \parallel \text{from\_state} \parallel \text{to\_state} \parallel \text{actor\_id} \parallel \text{timestamp}\right)$$

Attempted illegal transitions (such as `QUEUED -> RESOLVED`) or unauthorized actions are strictly rejected with HTTP 400/403.

---

## 3. 4-Panel Analyst Investigation Workbench

The workbench synthesizes multi-modal intelligence generated at transaction scoring time:

1. **Panel A (Decision & Signals)**: Unified risk score $R \in [0, 1000]$, dynamic decision action (`MANUAL_REVIEW`), signal availability status (`FULL`), and calibrated probabilities ($p_{\text{xgb}}, p_{\text{behav}}, p_{\text{graph}}, p_{\text{gnn}}$).
2. **Panel B (Why - Explainability)**: Deterministic reason codes (`RC-VELOCITY-002`, `RC-GRAPH-004`) and top TreeSHAP risk-increasing/reducing feature attributions.
3. **Panel C (What Happened - Timeline)**: Chronological user actions leading up to the transaction (`LOGIN_SUCCESS`, `PRODUCT_VIEW`, `CHECKOUT_ATTEMPT`).
4. **Panel D (What is Connected - Graph)**: 2-hop topological ego-network, shared devices/addresses/tokens, and residential vs fraud ring cluster classifications.

---

## 4. Closed-Loop Label Feedback & Retraining Governance

- **Append-Only Storage**: Dispositions are written to `data/feedback/analyst_labels/labels.jsonl` with an immutable `record_hash`.
- **Feedback Manifest**: `data/feedback/analyst_labels/feedback_manifest.json` tracks dataset versioning, total labels, and class balance.
- **Agreement Metrics**:
  $$\text{Model-Analyst Agreement} = \frac{\sum [\text{Model Flagged Fraud} == \text{Analyst Confirmed Fraud}]}{N}$$
  $$\text{Analyst Override Rate} = \frac{\sum [\text{Analyst Overrode Model Decision}]}{N}$$
- **Retraining Recommendation Policy**: Retraining is recommended only through explicit governance signals (`RECOMMEND_OFFLINE_RETRAINING`, requiring `SOC_MANAGER` review). **No automated or silent model overwrites in production.**

---

## 5. Security & Role-Based Access Control (RBAC)

| Action | `ANALYST` | `SENIOR_ANALYST` | `INVESTIGATOR` | `SOC_MANAGER` | `ML_OPERATOR` |
|---|:---:|:---:|:---:|:---:|:---:|
| View Case & Workbench | ✅ | ✅ | ✅ | ✅ | ✅ |
| Assign / Reassign Case | ❌ | ✅ | ❌ | ✅ | ❌ |
| Investigate & Add Notes | ✅ | ✅ | ✅ | ✅ | ❌ |
| Resolve Case | ✅ | ✅ | ✅ | ✅ | ❌ |
| Cancel Case | ❌ | ✅ | ❌ | ✅ | ❌ |
| Approve Retraining | ❌ | ❌ | ❌ | ✅ | ❌ |
| View Drift & Metrics | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 6. SOC REST API Reference

- `POST /v1/soc/cases`: Ingests case from serving gateway.
- `GET /v1/soc/cases`: Lists cases filtered by status.
- `GET /v1/soc/cases/{case_id}`: Retrieves full case details.
- `GET /v1/soc/cases/{case_id}/workbench`: Renders 4-panel analyst workbench view.
- `POST /v1/soc/cases/{case_id}/assign`: Assigns case to an analyst.
- `POST /v1/soc/cases/{case_id}/transition`: Performs validated state machine transition.
- `POST /v1/soc/cases/{case_id}/resolve`: Resolves case and records label in feedback engine.
- `GET /v1/soc/metrics`: Returns queue depth, agreement rates, override rates, and retraining recommendations.
