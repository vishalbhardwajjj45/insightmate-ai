-- Production Payment & Order Management Database Schema (PostgreSQL 16)
-- Use this schema reference to verify table names, foreign keys, and available composite indexes.

CREATE TABLE customers (
    customer_id UUID PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    tier VARCHAR(32) NOT NULL DEFAULT 'STANDARD',
    region VARCHAR(16) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_customers_region_tier ON customers (region, tier);

CREATE TABLE merchants (
    merchant_id UUID PRIMARY KEY,
    merchant_code VARCHAR(64) NOT NULL UNIQUE,
    status VARCHAR(24) NOT NULL,
    settlement_currency CHAR(3) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE orders (
    order_id UUID PRIMARY KEY,
    customer_id UUID NOT NULL REFERENCES customers(customer_id),
    merchant_id UUID NOT NULL REFERENCES merchants(merchant_id),
    status VARCHAR(32) NOT NULL,
    currency CHAR(3) NOT NULL,
    total_amount_minor BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Composite index for tenant/customer order history sorted by newest first
CREATE INDEX idx_orders_customer_status_created ON orders (customer_id, status, created_at DESC);
-- Composite index for merchant settlement queries
CREATE INDEX idx_orders_merchant_created ON orders (merchant_id, created_at DESC);

CREATE TABLE payments (
    payment_id UUID PRIMARY KEY,
    order_id UUID NOT NULL REFERENCES orders(order_id),
    merchant_id UUID NOT NULL REFERENCES merchants(merchant_id),
    idempotency_key VARCHAR(128) NOT NULL UNIQUE,
    status VARCHAR(32) NOT NULL,
    amount_minor BIGINT NOT NULL,
    provider_ref VARCHAR(128),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Composite index for payment status polling and reconciliation
CREATE INDEX idx_payments_status_created ON payments (status, created_at);
CREATE INDEX idx_payments_order_id ON payments (order_id);
CREATE INDEX idx_payments_merchant_status ON payments (merchant_id, status, created_at DESC);

CREATE TABLE ledger_entries (
    entry_id BIGSERIAL PRIMARY KEY,
    transaction_id UUID NOT NULL,
    account_id UUID NOT NULL,
    direction VARCHAR(6) NOT NULL CHECK (direction IN ('DEBIT', 'CREDIT')),
    amount_minor BIGINT NOT NULL CHECK (amount_minor > 0),
    currency CHAR(3) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Composite index for account statement & balance audit queries
CREATE INDEX idx_ledger_account_created ON ledger_entries (account_id, created_at DESC);
CREATE INDEX idx_ledger_tx_id ON ledger_entries (transaction_id);

CREATE TABLE audit_events (
    event_id BIGSERIAL PRIMARY KEY,
    entity_type VARCHAR(64) NOT NULL,
    entity_id VARCHAR(128) NOT NULL,
    actor VARCHAR(128) NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_entity_created ON audit_events (entity_type, entity_id, created_at DESC);
