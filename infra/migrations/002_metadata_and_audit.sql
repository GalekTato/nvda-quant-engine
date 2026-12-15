-- 002_metadata_and_audit.sql
-- Tablas relacionales estándar para catálogo de activos, eventos fundamentales y auditoría
-- Referencia: docs/memory/ARCHITECTURE.md (Sec. 3) y docs/memory/DECISIONS.md (ADR-002, ADR-003)

-- 1. Catálogo de activos y su rol en el ecosistema NVDA
CREATE TABLE IF NOT EXISTS assets_metadata (
    ticker     TEXT        PRIMARY KEY,
    name       TEXT        NOT NULL,
    role       TEXT        NOT NULL CHECK (role IN ('target', 'proveedor', 'competidor', 'cliente', 'indice')),
    exchange   TEXT,
    currency   TEXT        NOT NULL DEFAULT 'USD',
    is_active  BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- Semilla inicial del ecosistema definido en DATA_CONTRACTS.md v1.0
INSERT INTO assets_metadata (ticker, name, role, exchange) VALUES
    ('NVDA', 'NVIDIA Corporation', 'target', 'NASDAQ'),
    ('TSM',  'Taiwan Semiconductor Manufacturing', 'proveedor', 'NYSE'),
    ('ASML', 'ASML Holding N.V.', 'proveedor', 'NASDAQ'),
    ('AMD',  'Advanced Micro Devices, Inc.', 'competidor', 'NASDAQ'),
    ('INTC', 'Intel Corporation', 'competidor', 'NASDAQ'),
    ('MSFT', 'Microsoft Corporation', 'cliente', 'NASDAQ'),
    ('META', 'Meta Platforms, Inc.', 'cliente', 'NASDAQ'),
    ('SOXX', 'iShares Semiconductor ETF', 'indice', 'NASDAQ'),
    ('QQQ',  'Invesco QQQ Trust', 'indice', 'NASDAQ')
ON CONFLICT (ticker) DO NOTHING;

-- 2. Eventos fundamentales (10-Q/10-K y earnings) con control estricto Point-in-Time
CREATE TABLE IF NOT EXISTS fundamental_events (
    event_id         BIGSERIAL        PRIMARY KEY,
    ticker           TEXT             NOT NULL REFERENCES assets_metadata(ticker),
    event_type       TEXT             NOT NULL,
    fiscal_period    TEXT,
    period_end_date  DATE,
    filing_date      DATE             NOT NULL,
    eps_actual       DOUBLE PRECISION,
    eps_estimate     DOUBLE PRECISION,
    eps_surprise_pct DOUBLE PRECISION,
    revenue          DOUBLE PRECISION,
    yoy_rev_growth   DOUBLE PRECISION,
    source           TEXT             NOT NULL DEFAULT 'sec_edgar',
    raw_payload      JSONB            NOT NULL DEFAULT '{}'::jsonb,
    ingested_at      TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    UNIQUE (ticker, event_type, filing_date, fiscal_period)
);

CREATE INDEX IF NOT EXISTS idx_fundamental_events_pit
    ON fundamental_events (ticker, filing_date DESC);

-- 3. Registro de salud y auditoría de ejecuciones del pipeline
CREATE TABLE IF NOT EXISTS pipeline_audit_log (
    run_id             UUID        NOT NULL,
    module             TEXT        NOT NULL,
    status             TEXT        NOT NULL CHECK (status IN ('started', 'success', 'warning', 'failed')),
    started_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at        TIMESTAMPTZ,
    rows_processed     BIGINT      NOT NULL DEFAULT 0,
    missing_rows_count BIGINT      NOT NULL DEFAULT 0,
    anomalies_detected JSONB       NOT NULL DEFAULT '[]'::jsonb,
    message            TEXT,
    PRIMARY KEY (run_id, module)
);

CREATE INDEX IF NOT EXISTS idx_pipeline_audit_log_module_time
    ON pipeline_audit_log (module, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_pipeline_audit_log_status_time
    ON pipeline_audit_log (status, started_at DESC);
