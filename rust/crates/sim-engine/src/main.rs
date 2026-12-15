use std::path::PathBuf;

use chrono::NaiveDate;
use clap::Parser;

use inference_runtime::InferenceEngine;
use shared_types::{AppConfig, QuantError, Result};
use sim_engine::{
    align_market_steps, compute_buy_and_hold, load_ohlcv_from_csv, load_ohlcv_from_db,
    load_snapshot_parquet, PerformanceMetrics, SimConfig, Simulator,
};

/// Last date of the historical snapshot used to train Champion `v1.0.0`.
const DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF: &str = "2026-12-11";

#[derive(Debug, Parser)]
#[command(
    name = "sim-engine",
    about = "Deterministic Long-Only + Cash backtesting and paper-trading engine for NVDA Quant Engine (ADR-007)"
)]
struct Cli {
    /// Path to versioned feature Parquet snapshot.
    #[arg(
        long,
        default_value = "artifacts/snapshots/features_v1.0_2026-12.parquet"
    )]
    snapshot_path: PathBuf,

    /// Directory containing `model.onnx` and `manifest.json`.
    #[arg(long, default_value = "artifacts/models/v1.0")]
    model_dir: PathBuf,

    /// Optional auxiliary CSV with NVDA OHLCV (`timestamp,open,high,low,close,volume,adj_close`).
    /// When omitted, loads NVDA bars directly from TimescaleDB `raw_market_ohlcv`.
    #[arg(long)]
    ohlcv_path: Option<PathBuf>,

    /// Optional PostgreSQL/TimescaleDB URL override (otherwise loaded from `.env` / `DATABASE_URL`).
    #[arg(long)]
    database_url: Option<String>,

    /// Inclusive start date (`YYYY-MM-DD`) for the simulation window.
    #[arg(long)]
    start_date: Option<NaiveDate>,

    /// Inclusive end date (`YYYY-MM-DD`) for the simulation window.
    #[arg(long)]
    end_date: Option<NaiveDate>,

    /// Optional known in-sample training cutoff (`YYYY-MM-DD`) for audit transparency.
    #[arg(long, default_value = DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF)]
    in_sample_cutoff: NaiveDate,

    /// Starting cash capital in USD.
    #[arg(long, default_value_t = 100_000.0)]
    initial_capital: f64,

    /// Commission in basis points per trade notional.
    #[arg(long, default_value_t = 5.0)]
    commission_bps: f64,

    /// Slippage in basis points applied adversely to fills.
    #[arg(long, default_value_t = 5.0)]
    slippage_bps: f64,

    /// Target annualized volatility for Volatility Targeting (e.g. 0.25 = 25%).
    #[arg(long, default_value_t = 0.25)]
    target_annual_vol: f64,

    /// Minimum `dir_prob` required to enter/hold a long position.
    #[arg(long, default_value_t = 0.52)]
    dir_prob_threshold: f64,

    /// Minimum `ret_pred` (5-day log return) required to enter/hold a long position.
    #[arg(long, default_value_t = 0.0)]
    ret_pred_threshold: f64,

    /// Stop-loss percentage below entry price (e.g. 0.08 = 8%).
    #[arg(long, default_value_t = 0.08)]
    stop_loss_pct: f64,

    /// Enable trailing stop-loss anchored to high-water mark instead of entry price.
    #[arg(long, default_value_t = false)]
    trailing_stop: bool,

    /// Optional rolling sample size for KS/PSI drift monitoring during simulation (0 = disabled).
    #[arg(long, default_value_t = 0)]
    drift_window: usize,

    /// Emit JSON summary instead of human-readable table.
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let mut engine = InferenceEngine::from_dir(&cli.model_dir)?;
    let feature_order = engine.manifest().feature_order.clone();
    let model_version = engine.manifest().model_version.clone();

    let snapshot_rows = load_snapshot_parquet(&cli.snapshot_path, &feature_order)?;
    let ohlcv_bars = if let Some(csv_path) = &cli.ohlcv_path {
        load_ohlcv_from_csv(csv_path)?
    } else {
        let db_url = match &cli.database_url {
            Some(url) => url.clone(),
            None => AppConfig::from_env()?.database_url,
        };
        load_ohlcv_from_db(&db_url, "NVDA").await?
    };

    let steps = align_market_steps(&ohlcv_bars, &snapshot_rows, cli.start_date, cli.end_date)?;

    let config = SimConfig {
        initial_capital: cli.initial_capital,
        commission_bps: cli.commission_bps,
        slippage_bps: cli.slippage_bps,
        target_annual_vol: cli.target_annual_vol,
        dir_prob_entry_threshold: cli.dir_prob_threshold,
        ret_pred_entry_threshold: cli.ret_pred_threshold,
        stop_loss_pct: cli.stop_loss_pct,
        trailing_stop: cli.trailing_stop,
        ..SimConfig::default()
    };
    let simulator = Simulator::new(config.clone())?;

    let drift_window = (cli.drift_window > 0).then_some(cli.drift_window);
    let strategy_result = simulator.run_with_engine(&mut engine, &steps, drift_window)?;

    let aligned_bars: Vec<_> = steps
        .iter()
        .filter(|s| s.is_valid_row)
        .skip(engine.manifest().window_size.saturating_sub(1))
        .map(|s| s.bar.clone())
        .collect();
    let benchmark_result = compute_buy_and_hold(&aligned_bars, &config);

    let sim_start = strategy_result
        .start_date
        .ok_or_else(|| QuantError::Validation("simulation produced empty equity curve".into()))?;
    let sim_end = strategy_result
        .end_date
        .ok_or_else(|| QuantError::Validation("simulation produced empty equity curve".into()))?;

    let includes_in_sample = sim_start <= cli.in_sample_cutoff;

    if cli.json {
        let payload = serde_json::json!({
            "model_version": model_version,
            "window": {
                "start_date": sim_start,
                "end_date": sim_end,
                "trading_days": strategy_result.metrics.trading_days,
                "in_sample_cutoff": cli.in_sample_cutoff,
                "includes_in_sample": includes_in_sample,
            },
            "config": config,
            "strategy": strategy_result.metrics,
            "buy_and_hold": benchmark_result.metrics,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        print_report(
            &model_version,
            sim_start,
            sim_end,
            cli.in_sample_cutoff,
            includes_in_sample,
            &strategy_result.metrics,
            &benchmark_result.metrics,
        );
    }

    Ok(())
}

fn print_report(
    model_version: &str,
    start_date: NaiveDate,
    end_date: NaiveDate,
    in_sample_cutoff: NaiveDate,
    includes_in_sample: bool,
    strategy: &PerformanceMetrics,
    benchmark: &PerformanceMetrics,
) {
    println!("============================================================================");
    println!(" NVDA Quant Engine — Deterministic Simulation Report (ADR-007)");
    println!("============================================================================");
    println!(" Model Version     : {model_version}");
    println!(
        " Window            : {start_date} -> {end_date} ({} trading days)",
        strategy.trading_days
    );
    if includes_in_sample {
        println!(
            " In-Sample Notice  : YES — window overlaps {model_version} training data (cutoff {in_sample_cutoff})."
        );
    } else {
        println!(
            " In-Sample Notice  : NO — strictly out-of-sample after cutoff {in_sample_cutoff}."
        );
    }
    println!("----------------------------------------------------------------------------");
    println!(
        " {:<26} | {:>20} | {:>20}",
        "Metric", "Strategy (Long+Cash)", "Buy & Hold (NVDA)"
    );
    println!("----------------------------------------------------------------------------");
    println!(
        " {:<26} | {:>19.2}$ | {:>19.2}$",
        "Final Equity", strategy.final_equity, benchmark.final_equity
    );
    println!(
        " {:<26} | {:>19.2}% | {:>19.2}%",
        "Total Return",
        strategy.total_return * 100.0,
        benchmark.total_return * 100.0
    );
    println!(
        " {:<26} | {:>19.2}% | {:>19.2}%",
        "CAGR",
        strategy.cagr * 100.0,
        benchmark.cagr * 100.0
    );
    println!(
        " {:<26} | {:>19.2}% | {:>19.2}%",
        "Annualized Volatility",
        strategy.annualized_volatility * 100.0,
        benchmark.annualized_volatility * 100.0
    );
    println!(
        " {:<26} | {:>20.3} | {:>20.3}",
        "Sharpe Ratio", strategy.sharpe_ratio, benchmark.sharpe_ratio
    );
    println!(
        " {:<26} | {:>19.2}% | {:>19.2}%",
        "Max Drawdown",
        -strategy.max_drawdown * 100.0,
        -benchmark.max_drawdown * 100.0
    );
    println!(
        " {:<26} | {:>20.3} | {:>20.3}",
        "Calmar Ratio", strategy.calmar_ratio, benchmark.calmar_ratio
    );
    println!(
        " {:<26} | {:>19.2}x | {:>19.2}x",
        "Annualized Turnover", strategy.annualized_turnover, benchmark.annualized_turnover
    );
    println!(
        " {:<26} | {:>19.2}% | {:>19.2}%",
        "Time in Market",
        strategy.time_in_market * 100.0,
        benchmark.time_in_market * 100.0
    );
    println!(
        " {:<26} | {:>20} | {:>20}",
        "Total Trades", strategy.total_trades, benchmark.total_trades
    );
    println!(
        " {:<26} | {:>20} | {:>20}",
        "Stop-Loss Triggers", strategy.stop_loss_triggers, benchmark.stop_loss_triggers
    );
    println!(
        " {:<26} | {:>20} | {:>20}",
        "Circuit Breaker Trips", strategy.circuit_breaker_trips, benchmark.circuit_breaker_trips
    );
    println!(
        " {:<26} | {:>19.2}$ | {:>19.2}$",
        "Total Commissions", strategy.total_commissions, benchmark.total_commissions
    );
    println!(
        " {:<26} | {:>19.2}$ | {:>19.2}$",
        "Total Slippage Cost", strategy.total_slippage_cost, benchmark.total_slippage_cost
    );
    println!("============================================================================");
}
