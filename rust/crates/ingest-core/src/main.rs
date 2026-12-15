mod audit;
mod db;
mod macro_provider;
mod provider;
mod sec_provider;

use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

use chrono::{NaiveDate, Utc};
use clap::{Parser, ValueEnum};
use shared_types::{AppConfig, AuditAnomaly, AuditStatus, RawMarketBar};
use sqlx::PgPool;
use tokio::time::sleep;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

use crate::audit::{
    validate_cross_ticker_calendar, validate_fundamental_events, validate_macro_series,
    validate_ticker_bars,
};
use crate::macro_provider::{MacroDataClient, DEFAULT_FRED_SERIES, SERIES_VIX};
use crate::provider::{MarketDataClient, ProviderMode};
use crate::sec_provider::{SecEdgarClient, NVDA_TICKER};

const AUDIT_MODULE_MARKET: &str = "ingest-core:market_ohlcv";
const AUDIT_MODULE_MACRO: &str = "ingest-core:macro_series";
const AUDIT_MODULE_FUNDAMENTALS: &str = "ingest-core:fundamental_events";
const REFERENCE_TICKER: &str = "NVDA";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum IngestMode {
    Market,
    Macro,
    Fundamentals,
    All,
}

#[derive(Debug, Parser)]
#[command(
    name = "ingest-core",
    about = "Market OHLCV, Macro (FRED/VIX), and SEC EDGAR Point-in-Time ingestion with Gate 1 audit"
)]
struct Cli {
    /// Pipeline to run: market, macro, fundamentals, or all
    #[arg(long, value_enum, default_value_t = IngestMode::Market)]
    mode: IngestMode,

    /// Inclusive start date (YYYY-MM-DD)
    #[arg(long, default_value = "2015-01-01")]
    start_date: NaiveDate,

    /// Inclusive end date (YYYY-MM-DD); defaults to today UTC
    #[arg(long)]
    end_date: Option<NaiveDate>,

    /// Optional comma-separated list of tickers (market mode only; defaults to active assets_metadata)
    #[arg(long, value_delimiter = ',')]
    tickers: Option<Vec<String>>,

    /// Data provider strategy for market mode: auto (yahoo -> stooq), yahoo, or stooq
    #[arg(long, value_enum, default_value_t = ProviderMode::Auto)]
    provider: ProviderMode,

    /// Delay between consecutive requests in milliseconds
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

    let pool = db::connect_pool(&config.database_url).await?;

    match cli.mode {
        IngestMode::Market => {
            run_market_ingest(&pool, &config, &cli, end_date, delay_ms).await?;
        }
        IngestMode::Macro => {
            run_macro_ingest(&pool, &config, cli.start_date, end_date, delay_ms).await?;
        }
        IngestMode::Fundamentals => {
            run_fundamentals_ingest(&pool, &config, cli.start_date, end_date).await?;
        }
        IngestMode::All => {
            run_market_ingest(&pool, &config, &cli, end_date, delay_ms).await?;
            run_macro_ingest(&pool, &config, cli.start_date, end_date, delay_ms).await?;
            run_fundamentals_ingest(&pool, &config, cli.start_date, end_date).await?;
        }
    }

    Ok(())
}

async fn run_market_ingest(
    pool: &PgPool,
    config: &AppConfig,
    cli: &Cli,
    end_date: NaiveDate,
    delay_ms: u64,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let run_id = Uuid::new_v4();
    info!(
        %run_id,
        start_date = %cli.start_date,
        %end_date,
        provider = ?cli.provider,
        delay_ms,
        "Starting ingest-core daily OHLCV run"
    );

    db::record_audit_start(pool, run_id, AUDIT_MODULE_MARKET).await?;

    let tickers: Vec<String> = match &cli.tickers {
        Some(list) if !list.is_empty() => list
            .iter()
            .map(|t| t.trim().to_ascii_uppercase())
            .filter(|t| !t.is_empty())
            .collect(),
        _ => db::fetch_active_assets(pool)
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

                let upserted = db::upsert_raw_market_bars(pool, &report.valid_bars).await?;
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
        pool,
        run_id,
        AUDIT_MODULE_MARKET,
        status,
        total_rows_upserted,
        total_missing_rows,
        &all_anomalies,
        &message,
    )
    .await?;

    info!(%run_id, status = status.as_str(), %message, "Completed market OHLCV run");

    if status == AuditStatus::Failed {
        return Err(message.into());
    }

    Ok(())
}

async fn run_macro_ingest(
    pool: &PgPool,
    config: &AppConfig,
    start_date: NaiveDate,
    end_date: NaiveDate,
    delay_ms: u64,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let run_id = Uuid::new_v4();
    info!(
        %run_id,
        %start_date,
        %end_date,
        "Starting ingest-core Point-in-Time macro run (FRED ALFRED + VIX)"
    );

    db::record_audit_start(pool, run_id, AUDIT_MODULE_MACRO).await?;

    let client = MacroDataClient::new(
        &config.http_user_agent,
        config.fred_api_key.clone(),
        config.request_timeout_secs,
        config.max_retries,
    )?;

    let mut total_rows_upserted = 0_i64;
    let mut total_dropped = 0_i64;
    let mut all_anomalies: Vec<AuditAnomaly> = Vec::new();
    let mut failed_series: Vec<String> = Vec::new();
    let total_series = DEFAULT_FRED_SERIES.len() + 1;

    // 1. FRED ALFRED series (DGS10, FEDFUNDS, CPIAUCSL)
    for (idx, series_id) in DEFAULT_FRED_SERIES.iter().enumerate() {
        if idx > 0 && delay_ms > 0 {
            sleep(Duration::from_millis(delay_ms)).await;
        }

        info!(series_id, "Fetching FRED ALFRED Point-in-Time series");
        match client
            .fetch_fred_series_pit(series_id, start_date, end_date)
            .await
        {
            Ok(raw_obs) => {
                let report = validate_macro_series(series_id, raw_obs);
                total_dropped += report.dropped_rows;

                if report.dropped_rows > 0 || !report.anomalies.is_empty() {
                    warn!(
                        series_id,
                        dropped = report.dropped_rows,
                        anomalies = report.anomalies.len(),
                        "Gate 1 reported macro anomalies"
                    );
                }

                let upserted =
                    db::upsert_raw_macro_series(pool, &report.valid_observations).await?;
                total_rows_upserted += upserted as i64;
                info!(
                    series_id,
                    valid_vintages = report.valid_observations.len(),
                    upserted,
                    "Upserted Point-in-Time vintages into raw_macro_series"
                );
                all_anomalies.extend(report.anomalies);
            }
            Err(err) => {
                error!(series_id, error = %err, "Failed ingesting FRED macro series");
                failed_series.push((*series_id).to_string());
                all_anomalies.push(AuditAnomaly {
                    ticker: (*series_id).to_string(),
                    timestamp: None,
                    code: "FETCH_FAILED".to_string(),
                    severity: "error".to_string(),
                    details: err.to_string(),
                });
            }
        }
    }

    // 2. VIX (^VIX via Yahoo Finance, fallback FRED VIXCLS)
    if delay_ms > 0 {
        sleep(Duration::from_millis(delay_ms)).await;
    }
    info!(series_id = SERIES_VIX, "Fetching VIX daily series");
    match client.fetch_vix(start_date, end_date).await {
        Ok(raw_obs) => {
            let report = validate_macro_series(SERIES_VIX, raw_obs);
            total_dropped += report.dropped_rows;

            if report.dropped_rows > 0 || !report.anomalies.is_empty() {
                warn!(
                    series_id = SERIES_VIX,
                    dropped = report.dropped_rows,
                    anomalies = report.anomalies.len(),
                    "Gate 1 reported VIX anomalies"
                );
            }

            let upserted = db::upsert_raw_macro_series(pool, &report.valid_observations).await?;
            total_rows_upserted += upserted as i64;
            info!(
                series_id = SERIES_VIX,
                valid_obs = report.valid_observations.len(),
                upserted,
                "Upserted VIX into raw_macro_series"
            );
            all_anomalies.extend(report.anomalies);
        }
        Err(err) => {
            error!(series_id = SERIES_VIX, error = %err, "Failed ingesting VIX");
            failed_series.push(SERIES_VIX.to_string());
            all_anomalies.push(AuditAnomaly {
                ticker: SERIES_VIX.to_string(),
                timestamp: None,
                code: "FETCH_FAILED".to_string(),
                severity: "error".to_string(),
                details: err.to_string(),
            });
        }
    }

    let status = if failed_series.len() == total_series {
        AuditStatus::Failed
    } else if !failed_series.is_empty() || !all_anomalies.is_empty() {
        AuditStatus::Warning
    } else {
        AuditStatus::Success
    };

    let message = format!(
        "Ingested {}/{} macro series ({}..={}); rows_upserted={}, dropped_rows={}, anomalies={}",
        total_series - failed_series.len(),
        total_series,
        start_date,
        end_date,
        total_rows_upserted,
        total_dropped,
        all_anomalies.len()
    );

    db::record_audit_finish(
        pool,
        run_id,
        AUDIT_MODULE_MACRO,
        status,
        total_rows_upserted,
        total_dropped,
        &all_anomalies,
        &message,
    )
    .await?;

    info!(%run_id, status = status.as_str(), %message, "Completed macro series run");

    if status == AuditStatus::Failed {
        return Err(message.into());
    }

    Ok(())
}

async fn run_fundamentals_ingest(
    pool: &PgPool,
    config: &AppConfig,
    start_date: NaiveDate,
    end_date: NaiveDate,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let run_id = Uuid::new_v4();
    info!(
        %run_id,
        ticker = NVDA_TICKER,
        %start_date,
        %end_date,
        "Starting ingest-core SEC EDGAR Point-in-Time fundamentals run"
    );

    db::record_audit_start(pool, run_id, AUDIT_MODULE_FUNDAMENTALS).await?;

    let sec_user_agent = match config.sec_edgar_user_agent.as_deref() {
        Some(ua) => ua,
        None => {
            let msg = "SEC_EDGAR_USER_AGENT is not configured in .env";
            let anomalies = vec![AuditAnomaly {
                ticker: NVDA_TICKER.to_string(),
                timestamp: None,
                code: "MISSING_CONFIG".to_string(),
                severity: "error".to_string(),
                details: msg.to_string(),
            }];
            db::record_audit_finish(
                pool,
                run_id,
                AUDIT_MODULE_FUNDAMENTALS,
                AuditStatus::Failed,
                0,
                0,
                &anomalies,
                msg,
            )
            .await?;
            return Err(msg.into());
        }
    };

    let client = SecEdgarClient::new(
        sec_user_agent,
        config.request_timeout_secs,
        config.max_retries,
    )?;

    match client.fetch_nvda_fundamentals(start_date, end_date).await {
        Ok(raw_events) => {
            let report = validate_fundamental_events(NVDA_TICKER, raw_events);

            if report.dropped_rows > 0 || !report.anomalies.is_empty() {
                warn!(
                    ticker = NVDA_TICKER,
                    dropped = report.dropped_rows,
                    anomalies = report.anomalies.len(),
                    "Gate 1 reported SEC EDGAR anomalies"
                );
            }

            let upserted = db::upsert_fundamental_events(pool, &report.valid_events).await?;
            let status = if report.valid_events.is_empty() {
                AuditStatus::Failed
            } else if report.dropped_rows > 0 || !report.anomalies.is_empty() {
                AuditStatus::Warning
            } else {
                AuditStatus::Success
            };

            let message = format!(
                "Ingested {} SEC EDGAR 10-Q/10-K events for {} ({}..={}); rows_upserted={}, dropped_rows={}, anomalies={}",
                report.valid_events.len(),
                NVDA_TICKER,
                start_date,
                end_date,
                upserted,
                report.dropped_rows,
                report.anomalies.len()
            );

            db::record_audit_finish(
                pool,
                run_id,
                AUDIT_MODULE_FUNDAMENTALS,
                status,
                upserted as i64,
                report.dropped_rows,
                &report.anomalies,
                &message,
            )
            .await?;

            info!(%run_id, status = status.as_str(), %message, "Completed SEC EDGAR fundamentals run");

            if status == AuditStatus::Failed {
                return Err(message.into());
            }

            Ok(())
        }
        Err(err) => {
            error!(ticker = NVDA_TICKER, error = %err, "Failed ingesting SEC EDGAR fundamentals");
            let anomalies = vec![AuditAnomaly {
                ticker: NVDA_TICKER.to_string(),
                timestamp: None,
                code: "FETCH_FAILED".to_string(),
                severity: "error".to_string(),
                details: err.to_string(),
            }];
            let message = format!("SEC EDGAR ingestion failed for {NVDA_TICKER}: {err}");
            db::record_audit_finish(
                pool,
                run_id,
                AUDIT_MODULE_FUNDAMENTALS,
                AuditStatus::Failed,
                0,
                0,
                &anomalies,
                &message,
            )
            .await?;
            Err(err.into())
        }
    }
}
