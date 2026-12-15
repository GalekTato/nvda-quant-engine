-- 001_hypertables.sql
-- Esquema de series temporales (TimescaleDB) para NVDA Quant Engine
-- Referencia: docs/memory/ARCHITECTURE.md (Sec. 3) y docs/memory/DATA_CONTRACTS.md (v1.0)

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Precios históricos y diarios sin alterar (OHLCV + adj_close)
CREATE TABLE IF NOT EXISTS raw_market_ohlcv (
    timestamp   TIMESTAMPTZ      NOT NULL,
    ticker      TEXT             NOT NULL,
    open        DOUBLE PRECISION NOT NULL,
    high        DOUBLE PRECISION NOT NULL,
    low         DOUBLE PRECISION NOT NULL,
    close       DOUBLE PRECISION NOT NULL,
    volume      BIGINT           NOT NULL,
    adj_close   DOUBLE PRECISION NOT NULL,
    source      TEXT             NOT NULL,
    ingested_at TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (timestamp, ticker)
);

SELECT create_hypertable('raw_market_ohlcv', 'timestamp', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_raw_market_ohlcv_ticker_time
    ON raw_market_ohlcv (ticker, timestamp DESC);

-- 2. Series macroeconómicas (FRED y VIX) con control estricto Point-in-Time
CREATE TABLE IF NOT EXISTS raw_macro_series (
    observation_date DATE             NOT NULL,
    series_id        TEXT             NOT NULL,
    value            DOUBLE PRECISION NOT NULL,
    release_date     DATE             NOT NULL,
    source           TEXT             NOT NULL,
    ingested_at      TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (observation_date, series_id, release_date)
);

SELECT create_hypertable('raw_macro_series', 'observation_date', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_raw_macro_series_pit
    ON raw_macro_series (series_id, release_date DESC, observation_date DESC);

-- 3. Feature Store alineado por día hábil de NVDA (Feature Set v1.0)
CREATE TABLE IF NOT EXISTS engineered_features (
    timestamp                TIMESTAMPTZ      NOT NULL,
    feature_set_version      TEXT             NOT NULL,

    -- A. Mercado y Técnico de NVDA (14 features)
    nvda_log_ret_1d          DOUBLE PRECISION,
    nvda_log_ret_5d          DOUBLE PRECISION,
    nvda_log_ret_20d         DOUBLE PRECISION,
    nvda_dist_sma20          DOUBLE PRECISION,
    nvda_dist_sma50          DOUBLE PRECISION,
    nvda_realized_vol_5d     DOUBLE PRECISION,
    nvda_realized_vol_20d    DOUBLE PRECISION,
    nvda_atr_norm_14d        DOUBLE PRECISION,
    nvda_garman_klass_vol    DOUBLE PRECISION,
    nvda_rsi_14              DOUBLE PRECISION,
    nvda_macd_line           DOUBLE PRECISION,
    nvda_macd_hist           DOUBLE PRECISION,
    nvda_bb_pos_20           DOUBLE PRECISION,
    nvda_rel_vol_20d         DOUBLE PRECISION,

    -- B. Ecosistema Semiconductores e Índices (10 features)
    tsm_ret_5d               DOUBLE PRECISION,
    asml_ret_5d              DOUBLE PRECISION,
    amd_ret_5d               DOUBLE PRECISION,
    intc_ret_5d              DOUBLE PRECISION,
    msft_ret_5d              DOUBLE PRECISION,
    meta_ret_5d              DOUBLE PRECISION,
    soxx_ret_5d              DOUBLE PRECISION,
    qqq_ret_5d               DOUBLE PRECISION,
    corr_nvda_soxx_20d       DOUBLE PRECISION,
    corr_nvda_qqq_20d        DOUBLE PRECISION,

    -- C. Macroeconomía — FRED y Mercado (Point-in-Time: release_date <= t)
    vix_level                DOUBLE PRECISION,
    vix_chg_5d               DOUBLE PRECISION,
    us10y_level              DOUBLE PRECISION,
    us10y_chg_5d             DOUBLE PRECISION,
    fed_funds_rate           DOUBLE PRECISION,
    cpi_yoy                  DOUBLE PRECISION,

    -- D. Fundamentales y Calendario — SEC EDGAR (Point-in-Time: filing_date <= t)
    days_to_next_earnings    INTEGER,
    days_since_last_earnings INTEGER,
    last_eps_surprise_pct    DOUBLE PRECISION,
    last_yoy_rev_growth      DOUBLE PRECISION,
    dow_sin                  DOUBLE PRECISION,
    dow_cos                  DOUBLE PRECISION,
    month_sin                DOUBLE PRECISION,
    month_cos                DOUBLE PRECISION,

    -- Variables Objetivo (Targets a t+5)
    target_dir_5d            SMALLINT CHECK (target_dir_5d IN (0, 1)),
    target_ret_5d            DOUBLE PRECISION,
    target_vol_5d            DOUBLE PRECISION,

    -- Control de calidad y warm-up (primeros 50 días hábiles = FALSE)
    is_valid_row             BOOLEAN          NOT NULL DEFAULT FALSE,
    created_at               TIMESTAMPTZ      NOT NULL DEFAULT NOW(),

    PRIMARY KEY (timestamp, feature_set_version)
);

SELECT create_hypertable('engineered_features', 'timestamp', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_engineered_features_version_time
    ON engineered_features (feature_set_version, timestamp DESC);
