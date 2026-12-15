use chrono::{DateTime, NaiveDate, Utc};
use shared_types::{
    AssetMetadata, AssetRole, AuditAnomaly, AuditStatus, FundamentalEvent, QuantError,
    RawMacroObservation, RawMarketBar, Result,
};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Row};
use uuid::Uuid;

const UPSERT_CHUNK_SIZE: usize = 2_000;

pub async fn connect_pool(database_url: &str) -> Result<PgPool> {
    PgPoolOptions::new()
        .max_connections(5)
        .connect(database_url)
        .await
        .map_err(|e| QuantError::Database(format!("failed to connect to PostgreSQL: {e}")))
}

pub async fn fetch_active_assets(pool: &PgPool) -> Result<Vec<AssetMetadata>> {
    let rows = sqlx::query(
        r#"
        SELECT ticker, name, role, exchange, currency, is_active
        FROM assets_metadata
        WHERE is_active = TRUE
        ORDER BY CASE WHEN ticker = 'NVDA' THEN 0 ELSE 1 END, ticker ASC
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying assets_metadata: {e}")))?;

    let mut assets = Vec::with_capacity(rows.len());
    for row in rows {
        let role_str: String = row
            .try_get("role")
            .map_err(|e| QuantError::Database(format!("invalid role column: {e}")))?;
        let role = AssetRole::from_db_str(&role_str).ok_or_else(|| {
            QuantError::Database(format!("unknown asset role in DB: {role_str}"))
        })?;

        assets.push(AssetMetadata {
            ticker: row
                .try_get("ticker")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            name: row
                .try_get("name")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            role,
            exchange: row
                .try_get("exchange")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            currency: row
                .try_get("currency")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            is_active: row
                .try_get("is_active")
                .map_err(|e| QuantError::Database(e.to_string()))?,
        });
    }

    Ok(assets)
}

pub async fn upsert_raw_market_bars(pool: &PgPool, bars: &[RawMarketBar]) -> Result<u64> {
    if bars.is_empty() {
        return Ok(0);
    }

    let mut total_affected = 0_u64;

    for chunk in bars.chunks(UPSERT_CHUNK_SIZE) {
        let timestamps: Vec<DateTime<Utc>> = chunk.iter().map(|b| b.timestamp).collect();
        let tickers: Vec<&str> = chunk.iter().map(|b| b.ticker.as_str()).collect();
        let opens: Vec<f64> = chunk.iter().map(|b| b.open).collect();
        let highs: Vec<f64> = chunk.iter().map(|b| b.high).collect();
        let lows: Vec<f64> = chunk.iter().map(|b| b.low).collect();
        let closes: Vec<f64> = chunk.iter().map(|b| b.close).collect();
        let volumes: Vec<i64> = chunk.iter().map(|b| b.volume).collect();
        let adj_closes: Vec<f64> = chunk.iter().map(|b| b.adj_close).collect();
        let sources: Vec<&str> = chunk.iter().map(|b| b.source.as_str()).collect();

        let result = sqlx::query(
            r#"
            INSERT INTO raw_market_ohlcv (
                timestamp, ticker, open, high, low, close, volume, adj_close, source
            )
            SELECT * FROM UNNEST(
                $1::timestamptz[],
                $2::text[],
                $3::double precision[],
                $4::double precision[],
                $5::double precision[],
                $6::double precision[],
                $7::bigint[],
                $8::double precision[],
                $9::text[]
            )
            ON CONFLICT (timestamp, ticker) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume,
                adj_close = EXCLUDED.adj_close,
                source = EXCLUDED.source,
                ingested_at = NOW()
            "#,
        )
        .bind(&timestamps)
        .bind(&tickers)
        .bind(&opens)
        .bind(&highs)
        .bind(&lows)
        .bind(&closes)
        .bind(&volumes)
        .bind(&adj_closes)
        .bind(&sources)
        .execute(pool)
        .await
        .map_err(|e| QuantError::Database(format!("failed upserting raw_market_ohlcv: {e}")))?;

        total_affected += result.rows_affected();
    }

    Ok(total_affected)
}

pub async fn upsert_raw_macro_series(
    pool: &PgPool,
    observations: &[RawMacroObservation],
) -> Result<u64> {
    if observations.is_empty() {
        return Ok(0);
    }

    let mut total_affected = 0_u64;

    for chunk in observations.chunks(UPSERT_CHUNK_SIZE) {
        let obs_dates: Vec<NaiveDate> = chunk.iter().map(|o| o.observation_date).collect();
        let series_ids: Vec<&str> = chunk.iter().map(|o| o.series_id.as_str()).collect();
        let values: Vec<f64> = chunk.iter().map(|o| o.value).collect();
        let release_dates: Vec<NaiveDate> = chunk.iter().map(|o| o.release_date).collect();
        let sources: Vec<&str> = chunk.iter().map(|o| o.source.as_str()).collect();

        let result = sqlx::query(
            r#"
            INSERT INTO raw_macro_series (
                observation_date, series_id, value, release_date, source
            )
            SELECT * FROM UNNEST(
                $1::date[],
                $2::text[],
                $3::double precision[],
                $4::date[],
                $5::text[]
            )
            ON CONFLICT (observation_date, series_id, release_date) DO UPDATE SET
                value = EXCLUDED.value,
                source = EXCLUDED.source,
                ingested_at = NOW()
            "#,
        )
        .bind(&obs_dates)
        .bind(&series_ids)
        .bind(&values)
        .bind(&release_dates)
        .bind(&sources)
        .execute(pool)
        .await
        .map_err(|e| QuantError::Database(format!("failed upserting raw_macro_series: {e}")))?;

        total_affected += result.rows_affected();
    }

    Ok(total_affected)
}

pub async fn upsert_fundamental_events(
    pool: &PgPool,
    events: &[FundamentalEvent],
) -> Result<u64> {
    if events.is_empty() {
        return Ok(0);
    }

    let mut tx = pool
        .begin()
        .await
        .map_err(|e| QuantError::Database(format!("failed starting fundamentals tx: {e}")))?;

    let mut total_affected = 0_u64;
    for ev in events {
        let result = sqlx::query(
            r#"
            INSERT INTO fundamental_events (
                ticker, event_type, fiscal_period, period_end_date, filing_date,
                eps_actual, eps_estimate, eps_surprise_pct, revenue, yoy_rev_growth,
                source, raw_payload
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            ON CONFLICT (ticker, event_type, filing_date, fiscal_period) DO UPDATE SET
                period_end_date = EXCLUDED.period_end_date,
                eps_actual = EXCLUDED.eps_actual,
                eps_estimate = EXCLUDED.eps_estimate,
                eps_surprise_pct = EXCLUDED.eps_surprise_pct,
                revenue = EXCLUDED.revenue,
                yoy_rev_growth = EXCLUDED.yoy_rev_growth,
                source = EXCLUDED.source,
                raw_payload = EXCLUDED.raw_payload,
                ingested_at = NOW()
            "#,
        )
        .bind(&ev.ticker)
        .bind(&ev.event_type)
        .bind(&ev.fiscal_period)
        .bind(ev.period_end_date)
        .bind(ev.filing_date)
        .bind(ev.eps_actual)
        .bind(ev.eps_estimate)
        .bind(ev.eps_surprise_pct)
        .bind(ev.revenue)
        .bind(ev.yoy_rev_growth)
        .bind(&ev.source)
        .bind(&ev.raw_payload)
        .execute(&mut *tx)
        .await
        .map_err(|e| QuantError::Database(format!("failed upserting fundamental_events: {e}")))?;

        total_affected += result.rows_affected();
    }

    tx.commit()
        .await
        .map_err(|e| QuantError::Database(format!("failed committing fundamentals tx: {e}")))?;

    Ok(total_affected)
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
