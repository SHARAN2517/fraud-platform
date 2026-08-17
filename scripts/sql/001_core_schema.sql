-- Postgres 16+ required for this schema.

-- =============================================================================
-- Fraud Detection Platform — Core Schema
-- Phase 1: Initial table definitions
-- =============================================================================

-- Label source provenance enum (needed for Phase 16 evaluation)
CREATE TYPE label_source_type AS ENUM (
    'analyst',         -- Human SOC analyst verdict
    'chargeback',      -- Payment processor chargeback notification
    'synthetic_seed',  -- Ground truth from synthetic data generator
    'rule_auto',       -- Automatically labeled by rule engine
    'model_auto'       -- Automatically labeled by ML model (high-confidence)
);

-- Customers: top-level identity
CREATE TABLE customers (
    customer_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    country         VARCHAR(3),
    risk_flags      JSONB DEFAULT '{}'::jsonb
);

-- Accounts: one customer may have multiple accounts
CREATE TABLE accounts (
    account_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    customer_id     UUID NOT NULL REFERENCES customers(customer_id),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- NOTE: account_age_days uses Postgres 12+ generated column syntax. 
    -- In practice this might need to be computed in application code instead.
    account_age_days INTEGER GENERATED ALWAYS AS (
        EXTRACT(DAY FROM (now() - created_at))
    ) STORED,
    mfa_enabled     BOOLEAN NOT NULL DEFAULT false,
    status          VARCHAR(20) NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'suspended', 'closed'))
);

-- Devices: fingerprinted devices
CREATE TABLE devices (
    device_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    first_seen_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    device_fingerprint_hash VARCHAR(64) NOT NULL,
    os                      VARCHAR(50),
    is_emulator_flag        BOOLEAN NOT NULL DEFAULT false
);

-- Junction: which accounts used which devices
CREATE TABLE account_devices (
    account_id   UUID NOT NULL REFERENCES accounts(account_id),
    device_id    UUID NOT NULL REFERENCES devices(device_id),
    first_used_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, device_id)
);

-- Payment tokens: tokenized payment instruments (NEVER raw PAN)
CREATE TABLE payment_tokens (
    token_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    token_type   VARCHAR(30) NOT NULL
        CHECK (token_type IN ('credit_card', 'debit_card', 'digital_wallet', 'bank_transfer', 'gift_card')),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Junction: which accounts used which payment tokens
CREATE TABLE account_payment_tokens (
    account_id   UUID NOT NULL REFERENCES accounts(account_id),
    token_id     UUID NOT NULL REFERENCES payment_tokens(token_id),
    first_used_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, token_id)
);

-- Addresses: shipping/billing addresses
CREATE TABLE addresses (
    address_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    country                 VARCHAR(3),
    region_hash             VARCHAR(64),
    is_freight_forwarder_flag BOOLEAN NOT NULL DEFAULT false
);

-- Junction: which accounts use which addresses
CREATE TABLE account_addresses (
    account_id    UUID NOT NULL REFERENCES accounts(account_id),
    address_id    UUID NOT NULL REFERENCES addresses(address_id),
    address_type  VARCHAR(20) NOT NULL
        CHECK (address_type IN ('billing', 'shipping', 'both')),
    PRIMARY KEY (account_id, address_id)
);

-- Merchants: business entities receiving payments
CREATE TABLE merchants (
    merchant_id  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    category     VARCHAR(100),
    risk_tier    VARCHAR(10) NOT NULL DEFAULT 'standard'
        CHECK (risk_tier IN ('low', 'standard', 'elevated', 'high'))
);

-- Sellers: individual sellers within a merchant/marketplace
CREATE TABLE sellers (
    seller_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    merchant_id  UUID NOT NULL REFERENCES merchants(merchant_id),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Transactions: the core event table
CREATE TABLE transactions (
    transaction_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id           UUID NOT NULL REFERENCES accounts(account_id),
    device_id            UUID REFERENCES devices(device_id),
    payment_token_id     UUID REFERENCES payment_tokens(token_id),
    shipping_address_id  UUID REFERENCES addresses(address_id),
    merchant_id          UUID REFERENCES merchants(merchant_id),
    seller_id            UUID REFERENCES sellers(seller_id),
    amount               NUMERIC(12, 2) NOT NULL,
    currency             VARCHAR(3) NOT NULL DEFAULT 'USD',
    billing_country      VARCHAR(3),
    shipping_country     VARCHAR(3),
    ip_risk_score        REAL CHECK (ip_risk_score >= 0 AND ip_risk_score <= 1),
    network_type         VARCHAR(20)
        CHECK (network_type IN ('residential', 'datacenter', 'vpn', 'mobile', 'unknown')),
    timestamp            TIMESTAMPTZ NOT NULL DEFAULT now(),
    status               VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'declined', 'held', 'reversed'))
);

-- Sessions: login/browsing sessions
CREATE TABLE sessions (
    session_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id      UUID NOT NULL REFERENCES accounts(account_id),
    device_id       UUID REFERENCES devices(device_id),
    ip_risk_score   REAL CHECK (ip_risk_score >= 0 AND ip_risk_score <= 1),
    login_velocity  INTEGER DEFAULT 0,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at        TIMESTAMPTZ
);

-- Labels: ground truth, decoupled from transactions for late-arriving labels
CREATE TABLE labels (
    label_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    transaction_id  UUID NOT NULL REFERENCES transactions(transaction_id),
    fraud_label     BOOLEAN NOT NULL,
    label_source    label_source_type NOT NULL DEFAULT 'synthetic_seed',
    labeled_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (transaction_id, label_source)
);

-- Risk scores: full signal breakdown per transaction (NFR6 auditability)
CREATE TABLE risk_scores (
    score_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    transaction_id  UUID NOT NULL REFERENCES transactions(transaction_id),
    ml_score        REAL CHECK (ml_score >= 0 AND ml_score <= 100),
    behavioral_score REAL CHECK (behavioral_score >= 0 AND behavioral_score <= 100),
    graph_score     REAL CHECK (graph_score >= 0 AND graph_score <= 100),
    rule_score      REAL CHECK (rule_score >= 0 AND rule_score <= 100),
    fused_score     REAL NOT NULL CHECK (fused_score >= 0 AND fused_score <= 100),
    risk_category   VARCHAR(10) NOT NULL
        CHECK (risk_category IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    model_version   VARCHAR(50) NOT NULL,
    computed_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Alerts: SOC-facing alert records for HIGH/CRITICAL transactions
CREATE TABLE alerts (
    alert_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    transaction_id  UUID NOT NULL REFERENCES transactions(transaction_id),
    risk_score      REAL NOT NULL,
    status          VARCHAR(20) NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'investigating', 'escalated', 'resolved_fraud', 'resolved_fp', 'closed')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Investigation notes: analyst actions and feedback on alerts
CREATE TABLE investigation_notes (
    note_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    alert_id        UUID NOT NULL REFERENCES alerts(alert_id),
    analyst_id      VARCHAR(100),
    action_taken    TEXT,
    feedback_label  BOOLEAN,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
