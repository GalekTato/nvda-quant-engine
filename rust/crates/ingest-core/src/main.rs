mod audit;
mod db;
mod provider;

use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

use chrono::{NaiveDate, Utc};
use clap::Parser;
use shared_types::{AppConfig, AuditAnomaly, AuditStatus, RawMarketBar};
use tokio::time::sleep;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

use crate::audit::{validate_cross_ticker_calendar, validate_ticker_bars};
use crate::provider::{MarketDataClient, ProviderMode};

const AUDIT_MODULE: &str = "ingest-core:market_ohlcv";
const REFERENCE_TICKER: &str = "NVDA";

#[derive(Debug, Parser)]
#[command(name = "ingest-core", about = "Daily OHLCV ingestion and Gate 1 audit")]
struct Cli {
    /// Inclusive start date (YYYY-MM-DD)
    #[arg(long, default_value = "2015-01-01")]
    start_date: NaiveDate,

    /// Inclusive end date (YYYY-MM-DD); defaults to today UTC
    #[arg(long)]
    end_date: Option<NaiveDate>,

    /// Optional comma-separated list of tickers (defaults to active assets_metadata)
    #[arg(long, value_delimiter = ',')]
    tickers: Option<Vec<String>>,

    /// Data provider strategy: auto (yahoo -> stooq), yahoo, or stooq
    #[arg(long, value_enum, default_value_t = ProviderMode::Auto)]
    provider: ProviderMode,

    /// Delay between consecutive ticker requests in milliseconds
    #[arg(long)]
    delay_ms: Option<u64>,
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let config = AppConfig::from_env()?;

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let end_date = cli.end_date.unwrap_or_else(|| Utc::now().date_naive());
    let delay_ms = cli.delay_ms.unwrap_or(config.inter_ticker_delay_ms);

    let run_id = Uuid::new_v4();
    info!(
        %run_id,
        start_date = %cli.start_date,
        %end_date,
        provider = ?cli.provider,
        delay_ms,
        "Starting ingest-core daily OHLCV run"
    );

    let pool = db::connect_pool(&config.database_url).await?;
    db::record_audit_start(&pool, run_id, AUDIT_MODULE).await?;

    let tickers: Vec<String> = match cli.tickers {
        Some(list) if !list.is_empty() => list
            .into_iter()
            .map(|t| t.trim().to_ascii_uppercase())
            .filter(|t| !t.is_empty())
            .collect(),
        _ => db::fetch_active_assets(&pool)
            .await?
            .into_iter()
            .map(|a| a.ticker)
            .collect(),
    };

    let client = MarketDataClient::new(
        &config.http_user_agent,
        config.request_timeout_secs,
        config.max_retries,
    )?;

    let mut total_rows_upserted = 0_i64;
    let mut total_missing_rows = 0_i64;
    let mut all_anomalies: Vec<AuditAnomaly> = Vec::new();
    let mut failed_tickers: Vec<String> = Vec::new();
    let mut bars_by_ticker: HashMap<String, Vec<RawMarketBar>> = HashMap::new();

    for (idx, ticker) in tickers.iter().enumerate() {
        if idx > 0 && delay_ms > 0 {
            sleep(Duration::from_millis(delay_ms)).await;
        }

        info!(ticker, "Fetching daily OHLCV bars");
        match client
            .fetch_daily_bars(ticker, cli.start_date, end_date, cli.provider)
            .await
        {
            Ok(raw_bars) => {
                let report = validate_ticker_bars(ticker, raw_bars);
                total_missing_rows += report.missing_rows_count;

                if report.dropped_rows > 0 || !report.anomalies.is_empty() {
                    warn!(
                        ticker,
                        dropped = report.dropped_rows,
                        anomalies = report.anomalies.len(),
                        "Gate 1 reported ticker anomalies"
                    );
                }

                let upserted = db::upsert_raw_market_bars(&pool, &report.valid_bars).await?;
                total_rows_upserted += upserted as i64;
                info!(
                    ticker,
                    valid_bars = report.valid_bars.len(),
                    upserted,
                    "Upserted daily bars into raw_market_ohlcv"
                );

                all_anomalies.extend(report.anomalies);
                bars_by_ticker.insert(ticker.clone(), report.valid_bars);
            }
            Err(err) => {
                error!(ticker, error = %err, "Failed ingesting ticker");
                failed_tickers.push(ticker.clone());
                all_anomalies.push(AuditAnomaly {
                    ticker: ticker.clone(),
                    timestamp: None,
                    code: "FETCH_FAILED".to_string(),
                    severity: "error".to_string(),
                    details: err.to_string(),
                });
            }
        }
    }

    // Cross-ticker Gate 1 calendar check against NVDA reference dates
    if let Some(ref_bars) = bars_by_ticker.get(REFERENCE_TICKER) {
        let ref_dates: BTreeSet<NaiveDate> =
            ref_bars.iter().map(|b| b.timestamp.date_naive()).collect();
        for (ticker, bars) in &bars_by_ticker {
            let (missing, anomalies) =
                validate_cross_ticker_calendar(REFERENCE_TICKER, &ref_dates, ticker, bars);
            total_missing_rows += missing;
            all_anomalies.extend(anomalies);
        }
    }

    let status = if failed_tickers.len() == tickers.len() {
        AuditStatus::Failed
    } else if !failed_tickers.is_empty() || !all_anomalies.is_empty() {
        AuditStatus::Warning
    } else {
        AuditStatus::Success
    };

    let message = format!(
        "Ingested {}/{} tickers ({}..={}); rows_upserted={}, missing_rows={}, anomalies={}",
        tickers.len() - failed_tickers.len(),
        tickers.len(),
        cli.start_date,
        end_date,
        total_rows_upserted,
        total_missing_rows,
        all_anomalies.len()
    );

    db::record_audit_finish(
        &pool,
        run_id,
        AUDIT_MODULE,
        status,
        total_rows_upserted,
        total_missing_rows,
        &all_anomalies,
        &message,
    )
    .await?;

    info!(%run_id, status = status.as_str(), %message, "Completed ingest-core run");

    if status == AuditStatus::Failed {
        return Err(message.into());
    }

    Ok(())
}
