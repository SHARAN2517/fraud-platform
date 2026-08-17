# Phase 3 — Feature Engineering & Feature Store Documentation

## 1. Executive Summary & Architecture

Phase 3 implements a point-in-time correct, zero-leakage, reproducible **Feature Engineering & Feature Store Layer** for the Adaptive Graph-Based E-Commerce Fraud Intelligence Platform.

It transforms Phase 2 synthetic datasets (`sql/*.csv`, `graph/*.csv`, `auxiliary/*.csv`) into structured, versioned, and documented tabular feature matrices consumed by downstream models across Phase 4 through Phase 11.

```
                      PHASE 2 RAW SYNTHETIC DATA
                 (SQL Tables, Graph Edges, Auxiliary Logs)
                                  │
                                  ▼
                      Phase2DataLoader (loader.py)
                    - UTC ISO8601 Timestamp Normalization
                    - Chronological Sorting
                                  │
                                  ▼
                     FeatureExtractor (extractor.py)
                Stateful & Vectorized Point-in-Time Engine
              Features(T) = f(Events <= T, Txns < T, Event T)
                                  │
       ┌──────────────────────────┼──────────────────────────┐
       ▼                          ▼                          ▼
Transaction Context        Behavioral Dynamics         Graph & Entity
(Context, History, Vel)   (Sessions, Deviations)    (Devices, Nets, Graph)
       │                          │                          │
       └──────────────────────────┼──────────────────────────┘
                                  ▼
                    FeatureValidator (validation.py)
              - Schema & Dtype Completeness
              - Legal Nullability Enforcement
              - Zero-Variance Feature Flagging
              - Multicollinearity & Stability Diagnostics
                                  │
                                  ▼
                     FeaturePipeline (pipeline.py)
             - Preserves Phase 2 Chronological Splits
             - Exports Partitioned Training/Val/Test/Drift Sets
             - Serializes Feature Registry Catalog & Quality Reports
```

---

## 2. Point-in-Time Correctness & Anti-Leakage Invariants

For every transaction occurring at timestamp $T$:
$$\text{Features}(T) = f(\text{Events} \le T, \text{Transactions} < T, \text{Current Transaction } T)$$

### 2.1 Information Accessibility Invariants
1. **Historical Transactions ($t < T$)**: Only prior completed transactions for the account/device/token/merchant are aggregated.
2. **Current Transaction ($T$)**: Attributes known at checkout (`amount`, `currency`, `billing_country`, `shipping_country`, `ip_risk_score`, `network_type`, `merchant_category`, `merchant_risk_tier`).
3. **Session Browsing ($t \le T$)**: In-session events (`product_view`, `search`, `add_to_cart`, `password_change`, `payment_method_change`) occurring up to transaction time $T$.
4. **Strictly Forbidden**: Future transactions ($t > T$), future chargebacks, fraud labels (`fraud_label`, `fraud_pattern`, `fraud_severity`), future graph edges ($first\_seen > T$).

### 2.2 Adversarial Leakage Verification
The test suite in [`tests/unit/test_feature_leakage.py`](file:///C:/Users/Poorvithi%20C%20R/.gemini/antigravity/scratch/fraud-platform/tests/unit/test_feature_leakage.py) enforces 6 adversarial invariants:
- **Future Event Injection**: Adding transactions at $T+1$ does not alter any feature calculated at $T$.
- **Dataset Truncation**: Computing features on a truncated subset produces byte-identical values to the corresponding prefix of the full dataset.
- **Label Mutation Invariance**: Mutating ground-truth labels has 0.0 impact on feature values.
- **Row-Order Invariance**: Permuting the CSV row order produces identical feature vectors for every transaction ID.
- **Identical History Determinism**: Identical historical sequences produce identical feature values.
- **Ground-Truth Isolation**: Zero label columns appear in exported feature matrices.

---

## 3. The 12 Feature Families & Inventory

The platform registers **86 engineered features** across 12 families:

| # | Family | Key Features | Entity | Calculation Window | Nullable Policy |
|---|---|---|---|---|---|
| 1 | **Transaction Context** | `amount`, `log_amount`, `currency`, `merchant_category`, `merchant_risk_tier`, `billing_country`, `shipping_country`, `ip_risk_score`, `network_type` | Transaction | Current ($T$) | Non-nullable |
| 2 | **Account History** | `account_age_days`, `has_account_transaction_history`, `account_lifetime_txns`, `account_lifetime_spend`, `account_avg_amount_hist`, `account_median_amount_hist`, `account_amount_std_hist`, `account_distinct_merchants_hist`, `account_distinct_devices_hist`, `account_distinct_tokens_hist` | Account | Lifetime ($< T$) | Null if 0 prior txns |
| 3 | **Velocity Multi-Window** | `txns_last_1m`, `txns_last_5m`, `txns_last_15m`, `txns_last_1h`, `txns_last_6h`, `txns_last_24h`, `txns_last_7d`, `spend_last_1h`, `spend_last_24h`, `distinct_merchants_last_24h`, `distinct_devices_last_24h`, `distinct_tokens_last_24h` | Account | Sliding Windows ($< T$) | Non-nullable |
| 4 | **Session Dynamics** | `session_event_count_to_now`, `session_duration_seconds_to_now`, `session_products_viewed`, `session_searches`, `session_cart_adds`, `session_login_velocity`, `has_password_change_in_session`, `has_payment_change_in_session` | Session | Current Session ($\le T$) | Non-nullable |
| 5 | **Behavioral Deviation** | `has_sufficient_amount_history`, `amount_to_account_mean_ratio`, `amount_zscore_account`, `time_since_prev_txn_seconds`, `is_unusual_hour_for_account`, `is_unusual_category_for_account`, `behavioral_anomaly_composite_score` | Transaction / Account | Lifetime ($< T$) vs $T$ | Null if history < min_history |
| 6 | **Device Intelligence** | `device_age_days`, `is_new_device_for_account`, `device_account_count_prior`, `device_txn_count_prior`, `is_emulator_flag`, `device_os` | Device | Current & Lifetime ($< T$) | Non-nullable |
| 7 | **Network & IP** | `is_anonymous_network`, `network_account_count_prior`, `network_txn_count_prior`, `is_new_network_for_account` | Network | Current & Lifetime ($< T$) | Non-nullable |
| 8 | **Payment Token** | `payment_token_age_days`, `is_new_payment_token_for_account`, `token_account_count_prior`, `token_txn_count_prior`, `payment_token_type` | Token | Current & Lifetime ($< T$) | Non-nullable |
| 9 | **Address & Geography** | `is_freight_forwarder_flag`, `is_new_address_for_account`, `address_account_count_prior`, `billing_shipping_country_match`, `account_country_shipping_country_match` | Address | Current & Lifetime ($< T$) | Non-nullable |
| 10 | **Merchant & Seller** | `merchant_txn_count_prior`, `merchant_account_count_prior`, `seller_txn_count_prior`, `is_new_merchant_for_account`, `is_new_seller_for_account` | Merchant / Seller | Lifetime ($< T$) | Non-nullable |
| 11 | **Graph-Derived Tabular** | `account_device_degree_prior`, `account_token_degree_prior`, `account_address_degree_prior`, `shared_device_account_count_prior`, `shared_address_account_count_prior`, `is_in_shared_device_cluster`, `is_in_shared_address_cluster` | Graph Cluster | Lifetime ($< T$) | Non-nullable |
| 12 | **Temporal & Cyclical** | `hour_of_day`, `day_of_week`, `day_of_month`, `sin_hour`, `cos_hour`, `sin_day_of_week`, `cos_day_of_week`, `is_weekend` | Transaction | Current ($T$) | Non-nullable |

---

## 4. Definitions & Statistical Guardrails

### 4.1 Definition of "New"
- `is_new_device_for_account`: True if and only if the `device_id` has never been observed in a transaction with this `account_id` prior to timestamp $T$.
- `is_new_payment_token_for_account`: True if and only if the `payment_token_id` has never been observed with this `account_id` prior to timestamp $T$.
- `is_new_address_for_account`: True if and only if the `shipping_address_id` has never been shipped to by this `account_id` prior to timestamp $T$.
- `is_new_merchant_for_account`: True if and only if this `account_id` has never transacted with `merchant_id` prior to timestamp $T$.

### 4.2 Minimum History & Zero-History Semantics
For cold-start transactions (where `account_lifetime_txns == 0`):
- `has_account_transaction_history = False`
- `amount_to_account_mean_ratio = null`
- `amount_zscore_account = null`
- `time_since_prev_txn_seconds = null`
- `account_avg_amount_hist = null`, `account_median_amount_hist = null`, `account_amount_std_hist = null`

For z-score calculation:
- Requires `account_lifetime_txns >= 3` (`min_history_for_zscore = 3`) and `std > 0`.
- Otherwise, `amount_zscore_account = null` and `has_sufficient_amount_history = False`.

### 4.3 Deterministic Behavioral Composite Score
`behavioral_anomaly_composite_score` is a deterministic, rule-explainable heuristic combining normalized deviation components (0.0 to 100.0 scale):
$$\text{Score} = \text{clip}\left(\Delta_{\text{amount}} + \Delta_{\text{velocity}} + 15 \cdot \mathbb{I}_{\text{new\_dev}} + 15 \cdot \mathbb{I}_{\text{new\_tok}} + 5 \cdot \mathbb{I}_{\text{off\_hour}} + 20 \cdot \mathbb{I}_{\text{sec\_change}}, 0, 100\right)$$

---

## 5. Output Datasets & Split Preservation

Features are exported to `data/datasets/<dataset_name>/features/`:
- `training_features.csv` (Chronological Split: 2,455 rows / 58.8%)
- `validation_features.csv` (Chronological Split: 638 rows / 15.3%)
- `test_features.csv` (Chronological Split: 647 rows / 15.5%)
- `drift_test_features.csv` (Chronological Split: 434 rows / 10.4%)
- `full_feature_matrix.csv` (All 4,174 rows $\times$ 89 columns)
- `transaction_features.csv` (Specialized partition for Phase 4 Transaction ML)
- `behavioral_features.csv` (Specialized partition for Phase 5 Behavioral ML)
- `graph_features.csv` (Specialized partition for Phase 6 Graph Intelligence)
- `feature_registry.json` (Machine-readable metadata, formulas, data types, and upstream lineage)
- `feature_quality_report.json` (Full missingness, distribution percentiles, and validation status)

---

## 6. CLI Usage

Run the feature pipeline on any Phase 2 dataset:
```bash
python -m src.features.cli --dataset data/datasets/dev_1k
```
Or specify dataset name:
```bash
python -m src.features.cli --name dev_1k
```
