-- =============================================================================
-- Fraud Detection Platform — Indexes
-- Optimized for: transaction lookups, alert management, label joins, time-range queries
-- =============================================================================

-- Transactions: account + time range (most common analytical query)
CREATE INDEX idx_transactions_account_time ON transactions (account_id, timestamp DESC);

-- Transactions: merchant + time (merchant-level fraud rate queries)
CREATE INDEX idx_transactions_merchant_time ON transactions (merchant_id, timestamp DESC);

-- Transactions: device lookups (ring detection: which accounts share a device?)
CREATE INDEX idx_transactions_device ON transactions (device_id);

-- Transactions: payment token lookups (ring detection: shared payment methods)
CREATE INDEX idx_transactions_token ON transactions (payment_token_id);

-- Transactions: status filtering
CREATE INDEX idx_transactions_status ON transactions (status);

-- Labels: fast join to transactions + filter by source
CREATE INDEX idx_labels_transaction ON labels (transaction_id);
CREATE INDEX idx_labels_source ON labels (label_source);
CREATE INDEX idx_labels_fraud ON labels (fraud_label) WHERE fraud_label = true;

-- Risk scores: transaction lookup + time ordering
CREATE INDEX idx_risk_scores_transaction ON risk_scores (transaction_id);
CREATE INDEX idx_risk_scores_category ON risk_scores (risk_category);

-- Alerts: status filtering for SOC dashboard
CREATE INDEX idx_alerts_status ON alerts (status);
CREATE INDEX idx_alerts_created ON alerts (created_at DESC);
CREATE INDEX idx_alerts_score ON alerts (risk_score DESC);

-- Sessions: account + time range
CREATE INDEX idx_sessions_account ON sessions (account_id, started_at DESC);

-- Account-device junction: device lookups for graph queries
CREATE INDEX idx_account_devices_device ON account_devices (device_id);

-- Account-payment junction: token lookups for graph queries
CREATE INDEX idx_account_tokens_token ON account_payment_tokens (token_id);

-- Account-address junction: address lookups for graph queries
CREATE INDEX idx_account_addresses_address ON account_addresses (address_id);

-- Investigation notes: alert lookup
CREATE INDEX idx_investigation_alert ON investigation_notes (alert_id);
