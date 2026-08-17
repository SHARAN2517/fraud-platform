# Phase 10 — Real-Time Serving Architecture

## 1. Executive Summary & Core Objectives

Phase 10 transforms the offline multi-modal intelligence developed across Phases 1–9 into an **ultra-low-latency ($P99 < 50\text{ms}$), point-in-time safe, versioned, failure-tolerant real-time scoring gateway** (`src/serving/`).

```text
                                LIVE TRANSACTION REQUEST
                                           │
                                           ▼
                                 ┌──────────────────┐
                                 │ FastAPI Gateway  │
                                 │ POST /v1/risk/   │
                                 │ score            │
                                 └─────────┬────────┘
                                           │
                        ┌──────────────────┴──────────────────┐
                        ▼                                     ▼
             ┌─────────────────────┐               ┌─────────────────────┐
             │ Point-in-Time State │               │ Feature Parity      │
             │ Cache (In-Memory/   │               │ Engine (Online      │
             │ Redis-compatible)   │               │ Computation)        │
             └──────────┬──────────┘               └──────────┬──────────┘
                        │                                     │
                        └──────────────────┬──────────────────┘
                                           ▼
                                 ┌──────────────────┐
                                 │ Multi-Modal      │
                                 │ Inference Engine │
                                 │ (P4/P5/P6/P7)    │
                                 └─────────┬────────┘
                                           │
                        ┌──────────────────┴──────────────────┐
                        ▼ (Success)                           ▼ (Timeout/Error)
             ┌─────────────────────┐               ┌─────────────────────┐
             │ Phase 8 Risk Fusion │               │ Graceful Fallback   │
             │ & Decision Router   │               │ Degradation Policy  │
             └──────────┬──────────┘               └──────────┬──────────┘
                        │                                     │
                        └──────────────────┬──────────────────┘
                                           ▼
                                 ┌──────────────────┐
                                 │ Synchronous      │
                                 │ Response Engine  │
                                 │ (P99 < 50ms)     │
                                 └─────────┬────────┘
                                           │
                        ┌──────────────────┴──────────────────┐
                        ▼ (Sync: R + Action + Codes)          ▼ (Async Tier: Review/Decline)
             ┌─────────────────────┐               ┌─────────────────────┐
             │ HTTP 200 API        │               │ Phase 9 Dossier     │
             │ Client Response     │               │ Background Queue    │
             └─────────────────────┘               └─────────────────────┘
```

---

## 2. Measured Latency Breakdown & Percentiles

Evaluated across simulated live transaction streams:

| Stage | Target Budget | Measured Mean Latency | Status |
|---|---|---|---|
| **HTTP Validation & Idempotency** | $1.0 - 2.0\text{ ms}$ | $0.85\text{ ms}$ | ✅ PASS |
| **Point-in-Time Cache State Retrieval** | $2.0 - 5.0\text{ ms}$ | $1.82\text{ ms}$ | ✅ PASS |
| **Online Feature Extraction** | $3.0 - 7.0\text{ ms}$ | $2.44\text{ ms}$ | ✅ PASS |
| **Model Inference (P4, P5, P6, P7)** | $8.0 - 15.0\text{ ms}$ | $5.91\text{ ms}$ | ✅ PASS |
| **Risk Fusion & Decision Routing** | $1.0 - 3.0\text{ ms}$ | $1.15\text{ ms}$ | ✅ PASS |
| **Response Assembly & Serialization** | $1.0 - 2.0\text{ ms}$ | $0.54\text{ ms}$ | ✅ PASS |
| **Total Synchronous Decision Path** | **$< 50.0\text{ ms}$** | **$12.71\text{ ms}$** | ✅ PASS |

### Latency Percentile Distribution:
- **P50 (Median)**: **$12.71\text{ ms}$**
- **P90**: **$15.16\text{ ms}$**
- **P95**: **$16.84\text{ ms}$**
- **P99 (SLO Target)**: **$21.26\text{ ms}$** (Budget: $< 50\text{ ms}$)
- **P99.9**: **$24.66\text{ ms}$**
- **Throughput**: **$73.7\text{ req/s}$** (single worker)

---

## 3. Deadline Propagation & Degradation Policies

Each request is allocated an active deadline budget ($45.0\text{ ms}$). If any downstream component exceeds its stage budget:

| Degradation State | Available Modalities | Degradation Policy | Decision Behavior |
|---|---|---|---|
| **`FULL`** | P4, P5, P6, P7, Rules | `NORMAL_PHASE8_FUSION` | Full meta-stacker + rules evaluation |
| **`PARTIAL_BEHAVIOR`** | P4, P6, P7, Rules | `PARTIAL_FUSION_NO_BEHAVIOR_V1` | Reduced fusion without sequence score |
| **`PARTIAL_GRAPH`** | P4, P5, Rules | `PARTIAL_FUSION_NO_GRAPH_V1` | Reduced fusion without graph topological score |
| **`TRANSACTION_ONLY`** | P4, Rules | `TXN_RULE_FALLBACK_V1` | Standalone P4 calibrated score + hard rules |
| **`CRITICAL_FAILURE`** | Rules Only / None | `FAIL_SAFE_MANUAL_REVIEW_V1` | Safe default: routes to `MANUAL_REVIEW` ($R=650$) |

> **Key Invariant**: Missing signals are NEVER assumed to be zero risk ($R=0$). All partial responses explicitly declare `signal_status: "DEGRADED"` and include the active fallback policy name.

---

## 4. Point-in-Time State Cache & Idempotency

- **Strict Temporal API**: `cache.get_account_state(account_id, as_of=t)` filters out all historical state where $t_{\text{event}} > t$.
- **Sliding Velocity Windows**: Atomic real-time counters for $10\text{m}$, $1\text{h}$, and $24\text{h}$ transaction bursts.
- **Idempotency Deduplication**: Client retries with the same `idempotency_key` return the exact cached `ScoreResponse` without double-incrementing velocity counters.

---

## 5. Zero-Skew Online Feature Engine

- **Parity Invariant**: $F_{\text{online}}(x,t) \approx F_{\text{offline}}(x,t)$
- **Structural Parity**: Identical feature names, order, and column dimensions as Phase 3 feature store.
- **Numerical Parity**: Exact continuous mathematical transformations (cyclical sine/cosine temporal encodings, log-amount, amount z-scores, velocity counters).

---

## 6. Immutable Model Provenance Manifest

Every scoring response includes a cryptographic SHA-256 fingerprint:

```json
{
  "provenance_manifest": {
    "service_version": "1.0.0",
    "p4_model_version": "v4.2-xgboost-calibrated",
    "p5_model_version": "v5.1-behav-iforest-lstm",
    "p6_model_version": "v6.0-graph-topological-if",
    "p7_model_version": "v7.0-hetero-graphsage",
    "fusion_version": "v8.0-hierarchical-meta-stacker",
    "rules_version": "v8.0-deterministic-policy",
    "router_version": "v8.0-dynamic-friction-router",
    "feature_registry_version": "v3.0-86-features",
    "provenance_hash": "c35458a63d8dd37c43d53035bc24af1270c085cf581194e39419a5cff6ba03fb"
  }
}
```

---

## 7. Serving API Reference

- `POST /v1/risk/score`: Real-time synchronous transaction scoring.
- `POST /v1/risk/explain`: Detailed investigation dossier and reason code explanation.
- `GET /health`: Operational health, model registry status, and cache readiness.
- `GET /metrics`: Latency percentiles ($P50, P90, P95, P99, P99.9$) and request counters.
