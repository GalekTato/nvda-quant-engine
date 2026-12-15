use std::collections::HashMap;

use chrono::{DateTime, NaiveDate, Utc};
use shared_types::{
    AuditAnomaly, AuditStatus, EngineeredFeatureRow, FundamentalEvent, QuantError,
    RawMacroObservation, RawMarketBar, Result,
};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::features::FeatureInputs;

const UPSERT_CHUNK_SIZE: usize = 500;

pub async fn connect_pool(database_url: &str) -> Result<PgPool> {
    PgPoolOptions::new()
        .max_connections(5)
        .connect(database_url)
        .await
        .map_err(|e| QuantError::Database(format!("failed to connect to PostgreSQL: {e}")))
}

pub async fn load_feature_inputs(pool: &PgPool) -> Result<FeatureInputs> {
    let market_bars = fetch_raw_market_bars(pool).await?;
    let macro_observations = fetch_raw_macro_series(pool).await?;
    let fundamental_events = fetch_fundamental_events(pool).await?;

    Ok(FeatureInputs {
        market_bars,
        macro_observations,
        fundamental_events,
    })
}

async fn fetch_raw_market_bars(pool: &PgPool) -> Result<HashMap<String, Vec<RawMarketBar>>> {
    let rows = sqlx::query(
        r#"
        SELECT timestamp, ticker, open, high, low, close, volume, adj_close, source
        FROM raw_market_ohlcv
        ORDER BY ticker ASC, timestamp ASC
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying raw_market_ohlcv: {e}")))?;

    let mut grouped: HashMap<String, Vec<RawMarketBar>> = HashMap::new();
    for row in rows {
        let ticker: String = row
            .try_get("ticker")
            .map_err(|e| QuantError::Database(e.to_string()))?;
        let bar = RawMarketBar {
            timestamp: row
                .try_get("timestamp")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            ticker: ticker.clone(),
            open: row
                .try_get("open")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            high: row
                .try_get("high")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            low: row
                .try_get("low")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            close: row
                .try_get("close")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            volume: row
                .try_get("volume")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            adj_close: row
                .try_get("adj_close")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            source: row
                .try_get("source")
                .map_err(|e| QuantError::Database(e.to_string()))?,
        };
        grouped.entry(ticker).or_default().push(bar);
    }

    Ok(grouped)
}

async fn fetch_raw_macro_series(pool: &PgPool) -> Result<Vec<RawMacroObservation>> {
    let rows = sqlx::query(
        r#"
        SELECT observation_date, series_id, value, release_date, source
        FROM raw_macro_series
        ORDER BY series_id ASC, release_date ASC, observation_date ASC
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying raw_macro_series: {e}")))?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(RawMacroObservation {
            observation_date: row
                .try_get::<NaiveDate, _>("observation_date")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            series_id: row
                .try_get("series_id")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            value: row
                .try_get("value")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            release_date: row
                .try_get::<NaiveDate, _>("release_date")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            source: row
                .try_get("source")
                .map_err(|e| QuantError::Database(e.to_string()))?,
        });
    }

    Ok(out)
}

async fn fetch_fundamental_events(pool: &PgPool) -> Result<Vec<FundamentalEvent>> {
    let rows = sqlx::query(
        r#"
        SELECT ticker, event_type, COALESCE(fiscal_period, '') AS fiscal_period,
               period_end_date, filing_date, eps_actual, eps_estimate,
               eps_surprise_pct, revenue, yoy_rev_growth, source, raw_payload
        FROM fundamental_events
        ORDER BY ticker ASC, filing_date ASC, period_end_date ASC
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying fundamental_events: {e}")))?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(FundamentalEvent {
            ticker: row
                .try_get("ticker")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            event_type: row
                .try_get("event_type")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            fiscal_period: row
                .try_get("fiscal_period")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            period_end_date: row
                .try_get("period_end_date")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            filing_date: row
                .try_get("filing_date")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            eps_actual: row
                .try_get("eps_actual")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            eps_estimate: row
                .try_get("eps_estimate")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            eps_surprise_pct: row
                .try_get("eps_surprise_pct")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            revenue: row
                .try_get("revenue")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            yoy_rev_growth: row
                .try_get("yoy_rev_growth")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            source: row
                .try_get("source")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            raw_payload: row
                .try_get("raw_payload")
                .map_err(|e| QuantError::Database(e.to_string()))?,
        });
    }

    Ok(out)
}

pub async fn upsert_engineered_features(
    pool: &PgPool,
    rows: &[EngineeredFeatureRow],
) -> Result<u64> {
    if rows.is_empty() {
        return Ok(0);
    }

    let mut total_affected = 0_u64;

    for chunk in rows.chunks(UPSERT_CHUNK_SIZE) {
        let timestamps: Vec<DateTime<Utc>> = chunk.iter().map(|r| r.timestamp).collect();
        let versions: Vec<&str> = chunk
            .iter()
            .map(|r| r.feature_set_version.as_str())
            .collect();

        let nvda_log_ret_1d: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_log_ret_1d).collect();
        let nvda_log_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_log_ret_5d).collect();
        let nvda_log_ret_20d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_log_ret_20d).collect();
        let nvda_dist_sma20: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_dist_sma20).collect();
        let nvda_dist_sma50: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_dist_sma50).collect();
        let nvda_realized_vol_5d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_realized_vol_5d).collect();
        let nvda_realized_vol_20d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_realized_vol_20d).collect();
        let nvda_atr_norm_14d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_atr_norm_14d).collect();
        let nvda_garman_klass_vol: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_garman_klass_vol).collect();
        let nvda_rsi_14: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_rsi_14).collect();
        let nvda_macd_line: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_macd_line).collect();
        let nvda_macd_hist: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_macd_hist).collect();
        let nvda_bb_pos_20: Vec<Option<f64>> = chunk.iter().map(|r| r.nvda_bb_pos_20).collect();
        let nvda_rel_vol_20d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.nvda_rel_vol_20d).collect();

        let tsm_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.tsm_ret_5d).collect();
        let asml_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.asml_ret_5d).collect();
        let amd_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.amd_ret_5d).collect();
        let intc_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.intc_ret_5d).collect();
        let msft_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.msft_ret_5d).collect();
        let meta_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.meta_ret_5d).collect();
        let soxx_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.soxx_ret_5d).collect();
        let qqq_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.qqq_ret_5d).collect();
        let corr_nvda_soxx_20d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.corr_nvda_soxx_20d).collect();
        let corr_nvda_qqq_20d: Vec<Option<f64>> =
            chunk.iter().map(|r| r.corr_nvda_qqq_20d).collect();

        let vix_level: Vec<Option<f64>> = chunk.iter().map(|r| r.vix_level).collect();
        let vix_chg_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.vix_chg_5d).collect();
        let us10y_level: Vec<Option<f64>> = chunk.iter().map(|r| r.us10y_level).collect();
        let us10y_chg_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.us10y_chg_5d).collect();
        let fed_funds_rate: Vec<Option<f64>> = chunk.iter().map(|r| r.fed_funds_rate).collect();
        let cpi_yoy: Vec<Option<f64>> = chunk.iter().map(|r| r.cpi_yoy).collect();

        let days_to_next_earnings: Vec<Option<i32>> =
            chunk.iter().map(|r| r.days_to_next_earnings).collect();
        let days_since_last_earnings: Vec<Option<i32>> =
            chunk.iter().map(|r| r.days_since_last_earnings).collect();
        let last_eps_surprise_pct: Vec<Option<f64>> =
            chunk.iter().map(|r| r.last_eps_surprise_pct).collect();
        let last_yoy_rev_growth: Vec<Option<f64>> =
            chunk.iter().map(|r| r.last_yoy_rev_growth).collect();
        let dow_sin: Vec<Option<f64>> = chunk.iter().map(|r| r.dow_sin).collect();
        let dow_cos: Vec<Option<f64>> = chunk.iter().map(|r| r.dow_cos).collect();
        let month_sin: Vec<Option<f64>> = chunk.iter().map(|r| r.month_sin).collect();
        let month_cos: Vec<Option<f64>> = chunk.iter().map(|r| r.month_cos).collect();

        let target_dir_5d: Vec<Option<i16>> = chunk.iter().map(|r| r.target_dir_5d).collect();
        let target_ret_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.target_ret_5d).collect();
        let target_vol_5d: Vec<Option<f64>> = chunk.iter().map(|r| r.target_vol_5d).collect();
        let is_valid_row: Vec<bool> = chunk.iter().map(|r| r.is_valid_row).collect();

        let result = sqlx::query(
            r#"
            INSERT INTO engineered_features (
                timestamp, feature_set_version,
                nvda_log_ret_1d, nvda_log_ret_5d, nvda_log_ret_20d,
                nvda_dist_sma20, nvda_dist_sma50,
                nvda_realized_vol_5d, nvda_realized_vol_20d,
                nvda_atr_norm_14d, nvda_garman_klass_vol,
                nvda_rsi_14, nvda_macd_line, nvda_macd_hist,
                nvda_bb_pos_20, nvda_rel_vol_20d,
                tsm_ret_5d, asml_ret_5d, amd_ret_5d, intc_ret_5d,
                msft_ret_5d, meta_ret_5d, soxx_ret_5d, qqq_ret_5d,
                corr_nvda_soxx_20d, corr_nvda_qqq_20d,
                vix_level, vix_chg_5d, us10y_level, us10y_chg_5d,
                fed_funds_rate, cpi_yoy,
                days_to_next_earnings, days_since_last_earnings,
                last_eps_surprise_pct, last_yoy_rev_growth,
                dow_sin, dow_cos, month_sin, month_cos,
                target_dir_5d, target_ret_5d, target_vol_5d,
                is_valid_row
            )
            SELECT * FROM UNNEST(
                $1::timestamptz[], $2::text[],
                $3::double precision[], $4::double precision[], $5::double precision[],
                $6::double precision[], $7::double precision[],
                $8::double precision[], $9::double precision[],
                $10::double precision[], $11::double precision[],
                $12::double precision[], $13::double precision[], $14::double precision[],
                $15::double precision[], $16::double precision[],
                $17::double precision[], $18::double precision[], $19::double precision[], $20::double precision[],
                $21::double precision[], $22::double precision[], $23::double precision[], $24::double precision[],
                $25::double precision[], $26::double precision[],
                $27::double precision[], $28::double precision[], $29::double precision[], $30::double precision[],
                $31::double precision[], $32::double precision[],
                $33::integer[], $34::integer[],
                $35::double precision[], $36::double precision[],
                $37::double precision[], $38::double precision[], $39::double precision[], $40::double precision[],
                $41::smallint[], $42::double precision[], $43::double precision[],
                $44::boolean[]
            )
            ON CONFLICT (timestamp, feature_set_version) DO UPDATE SET
                nvda_log_ret_1d = EXCLUDED.nvda_log_ret_1d,
                nvda_log_ret_5d = EXCLUDED.nvda_log_ret_5d,
                nvda_log_ret_20d = EXCLUDED.nvda_log_ret_20d,
                nvda_dist_sma20 = EXCLUDED.nvda_dist_sma20,
                nvda_dist_sma50 = EXCLUDED.nvda_dist_sma50,
                nvda_realized_vol_5d = EXCLUDED.nvda_realized_vol_5d,
                nvda_realized_vol_20d = EXCLUDED.nvda_realized_vol_20d,
                nvda_atr_norm_14d = EXCLUDED.nvda_atr_norm_14d,
                nvda_garman_klass_vol = EXCLUDED.nvda_garman_klass_vol,
                nvda_rsi_14 = EXCLUDED.nvda_rsi_14,
                nvda_macd_line = EXCLUDED.nvda_macd_line,
                nvda_macd_hist = EXCLUDED.nvda_macd_hist,
                nvda_bb_pos_20 = EXCLUDED.nvda_bb_pos_20,
                nvda_rel_vol_20d = EXCLUDED.nvda_rel_vol_20d,
                tsm_ret_5d = EXCLUDED.tsm_ret_5d,
                asml_ret_5d = EXCLUDED.asml_ret_5d,
                amd_ret_5d = EXCLUDED.amd_ret_5d,
                intc_ret_5d = EXCLUDED.intc_ret_5d,
                msft_ret_5d = EXCLUDED.msft_ret_5d,
                meta_ret_5d = EXCLUDED.meta_ret_5d,
                soxx_ret_5d = EXCLUDED.soxx_ret_5d,
                qqq_ret_5d = EXCLUDED.qqq_ret_5d,
                corr_nvda_soxx_20d = EXCLUDED.corr_nvda_soxx_20d,
                corr_nvda_qqq_20d = EXCLUDED.corr_nvda_qqq_20d,
                vix_level = EXCLUDED.vix_level,
                vix_chg_5d = EXCLUDED.vix_chg_5d,
                us10y_level = EXCLUDED.us10y_level,
                us10y_chg_5d = EXCLUDED.us10y_chg_5d,
                fed_funds_rate = EXCLUDED.fed_funds_rate,
                cpi_yoy = EXCLUDED.cpi_yoy,
                days_to_next_earnings = EXCLUDED.days_to_next_earnings,
                days_since_last_earnings = EXCLUDED.days_since_last_earnings,
                last_eps_surprise_pct = EXCLUDED.last_eps_surprise_pct,
                last_yoy_rev_growth = EXCLUDED.last_yoy_rev_growth,
                dow_sin = EXCLUDED.dow_sin,
                dow_cos = EXCLUDED.dow_cos,
                month_sin = EXCLUDED.month_sin,
                month_cos = EXCLUDED.month_cos,
                target_dir_5d = EXCLUDED.target_dir_5d,
                target_ret_5d = EXCLUDED.target_ret_5d,
                target_vol_5d = EXCLUDED.target_vol_5d,
                is_valid_row = EXCLUDED.is_valid_row,
                created_at = NOW()
            "#,
        )
        .bind(&timestamps)
        .bind(&versions)
        .bind(&nvda_log_ret_1d)
        .bind(&nvda_log_ret_5d)
        .bind(&nvda_log_ret_20d)
        .bind(&nvda_dist_sma20)
        .bind(&nvda_dist_sma50)
        .bind(&nvda_realized_vol_5d)
        .bind(&nvda_realized_vol_20d)
        .bind(&nvda_atr_norm_14d)
        .bind(&nvda_garman_klass_vol)
        .bind(&nvda_rsi_14)
        .bind(&nvda_macd_line)
        .bind(&nvda_macd_hist)
        .bind(&nvda_bb_pos_20)
        .bind(&nvda_rel_vol_20d)
        .bind(&tsm_ret_5d)
        .bind(&asml_ret_5d)
        .bind(&amd_ret_5d)
        .bind(&intc_ret_5d)
        .bind(&msft_ret_5d)
        .bind(&meta_ret_5d)
        .bind(&soxx_ret_5d)
        .bind(&qqq_ret_5d)
        .bind(&corr_nvda_soxx_20d)
        .bind(&corr_nvda_qqq_20d)
        .bind(&vix_level)
        .bind(&vix_chg_5d)
        .bind(&us10y_level)
        .bind(&us10y_chg_5d)
        .bind(&fed_funds_rate)
        .bind(&cpi_yoy)
        .bind(&days_to_next_earnings)
        .bind(&days_since_last_earnings)
        .bind(&last_eps_surprise_pct)
        .bind(&last_yoy_rev_growth)
        .bind(&dow_sin)
        .bind(&dow_cos)
        .bind(&month_sin)
        .bind(&month_cos)
        .bind(&target_dir_5d)
        .bind(&target_ret_5d)
        .bind(&target_vol_5d)
        .bind(&is_valid_row)
        .execute(pool)
        .await
        .map_err(|e| QuantError::Database(format!("failed upserting engineered_features: {e}")))?;

        total_affected += result.rows_affected();
    }

    Ok(total_affected)
}

pub async fn fetch_valid_engineered_features(
    pool: &PgPool,
    feature_set_version: &str,
) -> Result<Vec<EngineeredFeatureRow>> {
    let rows = sqlx::query(
        r#"
        SELECT
            timestamp, feature_set_version,
            nvda_log_ret_1d, nvda_log_ret_5d, nvda_log_ret_20d,
            nvda_dist_sma20, nvda_dist_sma50,
            nvda_realized_vol_5d, nvda_realized_vol_20d,
            nvda_atr_norm_14d, nvda_garman_klass_vol,
            nvda_rsi_14, nvda_macd_line, nvda_macd_hist,
            nvda_bb_pos_20, nvda_rel_vol_20d,
            tsm_ret_5d, asml_ret_5d, amd_ret_5d, intc_ret_5d,
            msft_ret_5d, meta_ret_5d, soxx_ret_5d, qqq_ret_5d,
            corr_nvda_soxx_20d, corr_nvda_qqq_20d,
            vix_level, vix_chg_5d, us10y_level, us10y_chg_5d,
            fed_funds_rate, cpi_yoy,
            days_to_next_earnings, days_since_last_earnings,
            last_eps_surprise_pct, last_yoy_rev_growth,
            dow_sin, dow_cos, month_sin, month_cos,
            target_dir_5d, target_ret_5d, target_vol_5d,
            is_valid_row
        FROM engineered_features
        WHERE feature_set_version = $1 AND is_valid_row = TRUE
        ORDER BY timestamp ASC
        "#,
    )
    .bind(feature_set_version)
    .fetch_all(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying engineered_features: {e}")))?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let get_err = |e: sqlx::Error| QuantError::Database(e.to_string());
        out.push(EngineeredFeatureRow {
            timestamp: row.try_get("timestamp").map_err(get_err)?,
            feature_set_version: row.try_get("feature_set_version").map_err(get_err)?,
            nvda_log_ret_1d: row.try_get("nvda_log_ret_1d").map_err(get_err)?,
            nvda_log_ret_5d: row.try_get("nvda_log_ret_5d").map_err(get_err)?,
            nvda_log_ret_20d: row.try_get("nvda_log_ret_20d").map_err(get_err)?,
            nvda_dist_sma20: row.try_get("nvda_dist_sma20").map_err(get_err)?,
            nvda_dist_sma50: row.try_get("nvda_dist_sma50").map_err(get_err)?,
            nvda_realized_vol_5d: row.try_get("nvda_realized_vol_5d").map_err(get_err)?,
            nvda_realized_vol_20d: row.try_get("nvda_realized_vol_20d").map_err(get_err)?,
            nvda_atr_norm_14d: row.try_get("nvda_atr_norm_14d").map_err(get_err)?,
            nvda_garman_klass_vol: row.try_get("nvda_garman_klass_vol").map_err(get_err)?,
            nvda_rsi_14: row.try_get("nvda_rsi_14").map_err(get_err)?,
            nvda_macd_line: row.try_get("nvda_macd_line").map_err(get_err)?,
            nvda_macd_hist: row.try_get("nvda_macd_hist").map_err(get_err)?,
            nvda_bb_pos_20: row.try_get("nvda_bb_pos_20").map_err(get_err)?,
            nvda_rel_vol_20d: row.try_get("nvda_rel_vol_20d").map_err(get_err)?,
            tsm_ret_5d: row.try_get("tsm_ret_5d").map_err(get_err)?,
            asml_ret_5d: row.try_get("asml_ret_5d").map_err(get_err)?,
            amd_ret_5d: row.try_get("amd_ret_5d").map_err(get_err)?,
            intc_ret_5d: row.try_get("intc_ret_5d").map_err(get_err)?,
            msft_ret_5d: row.try_get("msft_ret_5d").map_err(get_err)?,
            meta_ret_5d: row.try_get("meta_ret_5d").map_err(get_err)?,
            soxx_ret_5d: row.try_get("soxx_ret_5d").map_err(get_err)?,
            qqq_ret_5d: row.try_get("qqq_ret_5d").map_err(get_err)?,
            corr_nvda_soxx_20d: row.try_get("corr_nvda_soxx_20d").map_err(get_err)?,
            corr_nvda_qqq_20d: row.try_get("corr_nvda_qqq_20d").map_err(get_err)?,
            vix_level: row.try_get("vix_level").map_err(get_err)?,
            vix_chg_5d: row.try_get("vix_chg_5d").map_err(get_err)?,
            us10y_level: row.try_get("us10y_level").map_err(get_err)?,
            us10y_chg_5d: row.try_get("us10y_chg_5d").map_err(get_err)?,
            fed_funds_rate: row.try_get("fed_funds_rate").map_err(get_err)?,
            cpi_yoy: row.try_get("cpi_yoy").map_err(get_err)?,
            days_to_next_earnings: row.try_get("days_to_next_earnings").map_err(get_err)?,
            days_since_last_earnings: row.try_get("days_since_last_earnings").map_err(get_err)?,
            last_eps_surprise_pct: row.try_get("last_eps_surprise_pct").map_err(get_err)?,
            last_yoy_rev_growth: row.try_get("last_yoy_rev_growth").map_err(get_err)?,
            dow_sin: row.try_get("dow_sin").map_err(get_err)?,
            dow_cos: row.try_get("dow_cos").map_err(get_err)?,
            month_sin: row.try_get("month_sin").map_err(get_err)?,
            month_cos: row.try_get("month_cos").map_err(get_err)?,
            target_dir_5d: row.try_get("target_dir_5d").map_err(get_err)?,
            target_ret_5d: row.try_get("target_ret_5d").map_err(get_err)?,
            target_vol_5d: row.try_get("target_vol_5d").map_err(get_err)?,
            is_valid_row: row.try_get("is_valid_row").map_err(get_err)?,
        });
    }

    Ok(out)
}

pub async fn record_audit_start(pool: &PgPool, run_id: Uuid, module: &str) -> Result<()> {
    sqlx::query(
        r#"
        INSERT INTO pipeline_audit_log (run_id, module, status, started_at)
        VALUES ($1, $2, $3, NOW())
        "#,
    )
    .bind(run_id)
    .bind(module)
    .bind(AuditStatus::Started.as_str())
    .execute(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed inserting audit start: {e}")))?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn record_audit_finish(
    pool: &PgPool,
    run_id: Uuid,
    module: &str,
    status: AuditStatus,
    rows_processed: i64,
    missing_rows_count: i64,
    anomalies: &[AuditAnomaly],
    message: &str,
) -> Result<()> {
    let anomalies_json = serde_json::to_value(anomalies)?;

    sqlx::query(
        r#"
        UPDATE pipeline_audit_log
        SET status = $3,
            finished_at = NOW(),
            rows_processed = $4,
            missing_rows_count = $5,
            anomalies_detected = $6,
            message = $7
        WHERE run_id = $1 AND module = $2
        "#,
    )
    .bind(run_id)
    .bind(module)
    .bind(status.as_str())
    .bind(rows_processed)
    .bind(missing_rows_count)
    .bind(anomalies_json)
    .bind(message)
    .execute(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed updating audit finish: {e}")))?;

    Ok(())
}
