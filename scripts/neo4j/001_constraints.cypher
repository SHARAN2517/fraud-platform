// =============================================================================
// Fraud Detection Platform — Neo4j Constraints & Indexes
// Node types: Customer, Account, Device, PaymentToken, Address, Merchant,
//             Seller, Transaction, IPNetwork
// =============================================================================

// --- Uniqueness Constraints ---
CREATE CONSTRAINT customer_id_unique IF NOT EXISTS
FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE;

CREATE CONSTRAINT account_id_unique IF NOT EXISTS
FOR (a:Account) REQUIRE a.account_id IS UNIQUE;

CREATE CONSTRAINT device_id_unique IF NOT EXISTS
FOR (d:Device) REQUIRE d.device_id IS UNIQUE;

CREATE CONSTRAINT token_id_unique IF NOT EXISTS
FOR (t:PaymentToken) REQUIRE t.token_id IS UNIQUE;

CREATE CONSTRAINT address_id_unique IF NOT EXISTS
FOR (a:Address) REQUIRE a.address_id IS UNIQUE;

CREATE CONSTRAINT merchant_id_unique IF NOT EXISTS
FOR (m:Merchant) REQUIRE m.merchant_id IS UNIQUE;

CREATE CONSTRAINT seller_id_unique IF NOT EXISTS
FOR (s:Seller) REQUIRE s.seller_id IS UNIQUE;

CREATE CONSTRAINT transaction_id_unique IF NOT EXISTS
FOR (t:Transaction) REQUIRE t.transaction_id IS UNIQUE;

CREATE CONSTRAINT ipnetwork_id_unique IF NOT EXISTS
FOR (n:IPNetwork) REQUIRE n.network_id IS UNIQUE;

// --- Property Indexes (for frequent lookups beyond uniqueness) ---
CREATE INDEX account_status_idx IF NOT EXISTS
FOR (a:Account) ON (a.status);

CREATE INDEX transaction_timestamp_idx IF NOT EXISTS
FOR (t:Transaction) ON (t.timestamp);

CREATE INDEX device_emulator_idx IF NOT EXISTS
FOR (d:Device) ON (d.is_emulator);

CREATE INDEX ipnetwork_type_idx IF NOT EXISTS
FOR (n:IPNetwork) ON (n.network_type);
