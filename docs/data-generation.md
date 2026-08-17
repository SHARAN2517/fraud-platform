# Synthetic E-Commerce Behavior & Fraud Simulation Engine (Phase 2)

## 1. Overview & Architecture

The **Phase 2 Synthetic Data Generator** simulates a realistic, temporally ordered e-commerce ecosystem consisting of customers, accounts, devices, networks, payment tokens, addresses, merchants, sellers, sessions, behavioral events, transactions, graph relationships, and ground-truth fraud labels.

```
                    Generator Config
                           │
                           ▼
                  Simulation Orchestrator
                           │
          ┌────────────────┼─────────────────┐
          ▼                ▼                 ▼
   Entity Generator   Behavior Engine   Fraud Engine
   (Customers/Accts/  (Chronological   (10 Temporal
    Devices/Merchants) Sessions/Events)  Fraud Scenarios)
          │                │                 │
          └────────────────┼─────────────────┘
                           ▼
                  Label & Ground Truth
                           │
                           ▼
                  Relationship Builder
                  (Neo4j Graph Schema)
                           │
                           ▼
                   Dataset Validator
                  (Integrity + Leakage)
                           │
                           ▼
                   Dataset Exporter
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
       sql/*.csv      graph/*.csv    auxiliary/*.csv
```

---

## 2. Directory & Output Structure

Datasets are exported into three clean directories preserving database and research contracts:

```
data/datasets/<dataset_name>/
├── sql/                        # Exact PostgreSQL 16 schema compatibility
│   ├── customers.csv
│   ├── accounts.csv
│   ├── devices.csv
│   ├── account_devices.csv
│   ├── payment_tokens.csv
│   ├── account_payment_tokens.csv
│   ├── addresses.csv
│   ├── account_addresses.csv
│   ├── merchants.csv
│   ├── sellers.csv
│   ├── sessions.csv
│   ├── transactions.csv
│   └── labels.csv
│
├── graph/                      # Neo4j graph data science export
│   ├── nodes.csv
│   └── relationships.csv
│
├── auxiliary/                  # Research & timeline artifacts
│   ├── products.csv
│   ├── events.csv
│   ├── ground_truth.csv
│   └── splits.csv
│
└── dataset_summary.json        # Machine-readable distribution and validation report
```

---

## 3. Entity Models & Realistic Distributions

### Customers (`customers.csv`)
Customers are generated according to 6 behavioral segments:
- `CASUAL`: Low frequency, small amounts, standard hours.
- `REGULAR`: Balanced weekly cadence, moderate basket sizes.
- `FREQUENT`: Daily multi-category shoppers.
- `HIGH_VALUE`: Elevated basket sizes, luxury and electronics categories.
- `MOBILE_HEAVY`: High mobile session ratio (>85%), mobile OS devices.
- `TRAVELING`: Cross-border sessions, diverse network profiles, international shipping.

### Accounts (`accounts.csv`)
1:1 with customers for legitimate users. Multi-account scenarios arise organically from coordinated fraud patterns (such as Promo Abuse or Fraud Rings).

### Devices & Networks (`devices.csv`, `sessions.csv`)
- Fingerprint hashes generated with SHA-256 hashes.
- OS distribution (iOS, Android, Windows, macOS, Linux).
- Legitimate device and address sharing (e.g., household members, roommates) modeled to ensure graph algorithms require multi-signal evidence rather than classifying every shared entity as fraud.

---

## 4. Behavioral Simulation Engine

Rather than generating transactions as isolated random rows, transactions **emerge naturally** from user sessions:

```
[LOGIN] ──> [SEARCH] ──> [PRODUCT_VIEW] ──> [ADD_TO_CART] ──> [CHECKOUT_STARTED] ──> [PAYMENT_ATTEMPT] ──> [TRANSACTION] ──> [LOGOUT]
```

Key principles:
1. **Chronological Ordering**: Event timestamps strictly advance within each session.
2. **Activity Scaling**: Total session and purchase generation scales to match target transaction goals.
3. **No Future Leakage**: Baselines are established strictly from past behavior.

---

## 5. The 10 Authoritative Fraud Scenarios

All 10 Phase 1 fraud patterns are implemented with temporal behavioral injection:

| Scenario | Concept | Behavioral Signals | Graph & Entity Relationships | Severity |
| :--- | :--- | :--- | :--- | :--- |
| `STOLEN_CARD` | Card-not-present fraud | Sudden new device + new payment token, elevated amounts | Account linked to high-risk token & device | `HIGH` |
| `ACCOUNT_TAKEOVER` | Credential stuffing / hijack | Failed login velocity spike, password/payment change, behavioral deviation | Account accessed via new device/IP | `CRITICAL` |
| `SYNTHETIC_IDENTITY` | Fabricated identity | Rapid high-value purchases immediately post-registration, freight forwarder address | Brand new isolated cluster | `HIGH` |
| `FRAUD_RING` | Coordinated multi-account | Synchronized purchasing across distinct accounts | Accounts densely connected via shared Device & Address | `CRITICAL` |
| `VELOCITY_BURST` | Rapid card depletion | Severe spike in transactions within minutes, escalating amounts | High temporal edge density | `HIGH` |
| `PROMO_ABUSE` | Incentive exploitation | Many new accounts created from same device/IP with qualifying purchases | Star graph of Accounts around 1 Device | `MEDIUM` |
| `FRIENDLY_FRAUD` | False dispute | Normal browsing, baseline-conforming purchase, legitimate device | Completely legitimate graph profile | `LOW` |
| `DEVICE_SPOOFING` | Emulator / randomization | Rapid device rotation, emulator flags active, datacenter IP | Account linked to multiple single-use devices | `HIGH` |
| `GEO_MISMATCH` | International card diversion | Billing country ≠ shipping country, freight forwarder address | Cross-border address relationship | `MEDIUM` |
| `RESELLER_MULE` | Marketplace laundering | Coordinated accounts funneling purchases through specific merchants/sellers | Mules sharing infrastructure around merchant | `HIGH` |

---

## 6. Chronological Dataset Splitting

To prevent lookahead bias and temporal data leakage in downstream ML phases:
1. **Train (60%)**: Initial historical period.
2. **Validation (15%)**: Intermediate tuning period.
3. **Test (15%)**: Out-of-time evaluation period.
4. **Drift Test (10%)**: Final period containing evolving fraud patterns and shifting distributions.

---

## 7. Validation & Anti-Leakage Suite

The dataset validator enforces 6 rule categories:
- **Uniqueness**: No duplicate primary keys across any entity.
- **Referential Integrity**: 100% of foreign keys resolve to existing entities.
- **Temporal Integrity**: `first_used_at <= last_used_at`, sessions and events are monotonic.
- **Graph Integrity**: All relationship source and target endpoints exist in `nodes.csv`.
- **Statistical Sanity**: Fraud rate and distribution conforms to configuration.
- **Data Leakage Prevention**: No transaction references accounts, devices, or payment tokens created at a future timestamp.

---

## 8. CLI Usage

Generate synthetic datasets using the CLI:

```bash
# Development dataset
python -m data.generator.cli --seed 42 --customers 1000 --transactions 5000 --days 90 --fraud-ratio 0.05

# Custom output dataset
python -m data.generator.cli --seed 99 --customers 5000 --transactions 25000 --days 180 --fraud-ratio 0.03 --name benchmark_v1
```
