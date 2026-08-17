# System Architecture — Fraud Detection & SOC Intelligence Platform

## 1. Problem Statement
E-commerce platforms lose revenue to coordinated fraud rings that rotate identities/devices/proxies. Single-signal defenses produce high false positives and negatives. The system fuses transactional, behavioral, device, network, and graph signals into a single explainable risk score.

## 2. Threat Model

| Adversary Capability | Description |
|---|---|
| Infrastructure Rotation | Rapidly changing IPs, proxies, and VPNs to evade IP blocking. |
| Identity Multiplication | Creating synthetic identities by mixing real and fake PII. |
| Device Spoofing | Emulating devices or altering browser fingerprints. |
| Payment Cycling | Testing stolen cards and rotating through multiple payment methods. |
| Behavioral Mimicry | Scripting bots to simulate human browsing patterns before checkout. |
| Shared Infrastructure Weakness | Fraud rings sharing addresses, devices, or IPs across multiple accounts. |

**Out of Scope:**
*   Infrastructure compromise (e.g., database breaches).
*   Insider threats.
*   White-box model attacks.

## 3. Architecture Overview

```mermaid
flowchart TD
    A[Event Ingestion] --> B[Feature Engineering]
    B --> C1[ML Model]
    B --> C2[Behavioral Anomaly]
    B --> C3[Graph Risk Engine]
    B --> C4[Rule Engine]
    C1 --> D[Risk Fusion Engine]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E[Risk Score + Explanation]
    E --> F[Decision: ALLOW/STEP-UP/HOLD]
    F --> G[SOC Investigation]
    G --> H[Analyst Feedback]
    H --> I[Retraining Pipeline]
    I --> C1
```

## 4. Data Model

**PostgreSQL (Relational)**
```mermaid
erDiagram
    CUSTOMER ||--o{ ACCOUNT : "has"
    ACCOUNT ||--o{ TRANSACTION : "makes"
    DEVICE ||--o{ TRANSACTION : "used_in"
```
*(Simplified due to space constraints, but captures core relations: Customers have accounts, accounts make transactions, devices are used in transactions.)*

**Neo4j (Graph)**
Nodes: Customer, Account, Device, PaymentToken, Address, Merchant, Seller, Transaction, IPNetwork
Relationships: 
- `(Account)-[:HAS_DEVICE]->(Device)`
- `(Account)-[:USED_TOKEN]->(PaymentToken)`
- `(Account)-[:LOCATED_AT]->(Address)`

## 5. Technology Stack

| Layer | Choice | Justification |
|---|---|---|
| API | FastAPI | High performance, async support, automatic OpenAPI docs. |
| DB | PostgreSQL | Robust relational storage, ACID compliance, JSONB support. |
| Graph | Neo4j | Native graph DB for fast multi-hop risk querying. |
| ML | XGBoost/LR | Interpretable, fast tabular data processing. |
| Behavioral | Isolation Forest | Effective unsupervised anomaly detection. |
| Streaming | Redis Streams | Lightweight event streaming, caching, and rate-limiting. |
| Dashboard | Streamlit | Rapid UI development for internal SOC tools in Python. |
| Containerization | Docker Compose | Simple multi-container orchestration for dev/testing. |

## 6. Event Schema

Events follow strict validation using Pydantic models (see `src/common/schemas.py`). 
All events include a `schema_version` field to ensure backward compatibility and smooth migrations.

## 7. ML Pipeline Overview

The ML pipeline consists of a 6-stage process:
1.  **Synthetic Data**: Generating robust labeled data representing complex fraud patterns.
2.  **Features**: Traditional transactional and user features.
3.  **Transaction Model**: Supervised learning (e.g., XGBoost) on tabular transaction data.
4.  **Behavioral Model**: Unsupervised learning for session anomaly detection.
5.  **Graph Features**: Extracting node/edge metrics from Neo4j for the fusion layer.
6.  **Fusion + Feedback Loop**: Combining model outputs with rules, allowing analyst feedback to retrain and improve accuracy.

## 8. SOC Workflow

The alert lifecycle is as follows:
1.  **Scored**: Transaction receives a high risk score.
2.  **Alert**: Event enters the SOC alert queue.
3.  **Investigation**: Analyst reviews the graph neighborhood and model explanations.
4.  **Analyst Action**: Analyst decides on the outcome (Fraud/Not Fraud).
5.  **Feedback**: Decision is recorded as a label.
6.  **Retraining**: New labeled data triggers ML retraining.

## 9. Non-Functional Requirements

*   **NFR1**: Latency - <300ms for sync scoring.
*   **NFR2**: Throughput - Support high event rates.
*   **NFR3**: Reliability - High uptime.
*   **NFR4**: Traceability - Every decision must be explainable.
*   **NFR5**: Extensibility - Easy to add new signals.
*   **NFR6**: Privacy - PII hashing.
*   **NFR7**: Security - API authentication.
*   **NFR8**: Reproducibility - Fixed random seeds.

## 10. Development Roadmap

| Phase | Name | Description |
|---|---|---|
| 1 | Scaffolding | Initial repo setup and architecture docs. |
| 2 | Data Gen | Synthetic fraud pattern generator. |
| 3 | Core APIs | FastAPI setup, health checks, schemas. |
| 4 | DB Layer | PostgreSQL models and migrations. |
| 5 | Graph Layer | Neo4j integration and ingestion. |
| 6 | Features | Feature engineering pipelines. |
| 7 | ML Models | Transaction and behavioral models. |
| 8 | Rule Engine | Deterministic risk rules. |
| 9 | Fusion Engine | Combining risk signals into a final score. |
| 10 | Real-time | Redis streams and async workers. |
| 11 | Dashboard | Streamlit SOC interface. |
| 12 | CI/CD | Testing and deployment pipelines. |
| 13 | E2E Testing | Full system integration tests. |
| 14 | Load Testing | Performance benchmarking. |
| 15 | Monitoring | Logging and metrics setup. |
| 16 | Documentation | Final polish of all developer and API docs. |

## 11. What We Deliberately Excluded

*   **GNN**: Not needed yet; graph features + XGBoost provides sufficient accuracy initially. (Reconsider if graph patterns become too complex for simple feature extraction).
*   **Kafka**: Redis Streams is sufficient for current volume. (Reconsider if throughput exceeds Redis capacity or multi-consumer groups become highly complex).
*   **Kubernetes**: Docker Compose is sufficient for MVP deployment. (Reconsider for auto-scaling production deployments).
*   **Deep Learning**: Tabular data doesn't usually benefit significantly from DL over tree-based methods. (Reconsider if dealing with raw text/image unstructured data).
