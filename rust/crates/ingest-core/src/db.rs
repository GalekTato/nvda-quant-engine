use chrono::{DateTime, Utc};
use shared_types::{AssetMetadata, AssetRole, AuditAnomaly, AuditStatus, QuantError, RawMarketBar, Result};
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
