use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::Path;

use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};
use arrow_schema::DataType;
use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

use inference_runtime::{CircuitBreakerStatus, GuardedPrediction, InferenceEngine};
use shared_types::{QuantError, RawMarketBar, Result};

use crate::config::SimConfig;
use crate::metrics::{compute_metrics, PerformanceMetrics};
use crate::portfolio::{AdjustedBar, EquityPoint, Portfolio, TradeReason, TradeRecord};

/// Feature row extracted from a versioned Parquet snapshot aligned with `manifest.feature_order`.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotRow {
    pub timestamp: DateTime<Utc>,
    pub date: NaiveDate,
    pub features: Vec<f64>,
    pub is_valid_row: bool,
}

/// Aligned daily market bar + feature vector ready for deterministic simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketStep {
    pub bar: AdjustedBar,
    pub features: Vec<f64>,
    pub is_valid_row: bool,
}

/// Target allocation decision produced at close of day `t` for execution at `open` of `t+1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalDecision {
    pub target_weight: f64,
    pub reason: TradeReason,
    pub breaker_status: CircuitBreakerStatus,
}

/// Complete auditable output of a deterministic backtest or paper-trading run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationResult {
    pub start_date: Option<NaiveDate>,
    pub end_date: Option<NaiveDate>,
    pub equity_curve: Vec<EquityPoint>,
    pub trades: Vec<TradeRecord>,
    pub metrics: PerformanceMetrics,
}

/// Deterministic Long-Only + Cash backtesting and paper-trading engine (ADR-007).
#[derive(Debug, Clone)]
pub struct Simulator {
    config: SimConfig,
}

impl Simulator {
    pub fn new(config: SimConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Converts a `GuardedPrediction` into a deterministic Long-Only target weight
    /// using Volatility Targeting on `vol_pred` and mandatory flat-to-cash on `Tripped`.
    pub fn decide_target_weight(&self, guarded: &GuardedPrediction) -> SignalDecision {
        let status = guarded.verdict.status;
        if status == CircuitBreakerStatus::Tripped {
            return SignalDecision {
                target_weight: 0.0,
                reason: TradeReason::CircuitBreakerTrip,
                breaker_status: status,
            };
        }

        let Some(pred) = guarded.prediction else {
            return SignalDecision {
                target_weight: 0.0,
                reason: TradeReason::CircuitBreakerTrip,
                breaker_status: CircuitBreakerStatus::Tripped,
            };
        };

        let dir_prob = f64::from(pred.dir_prob);
        let ret_pred = f64::from(pred.ret_pred);
        let vol_pred = f64::from(pred.vol_pred);

        if !dir_prob.is_finite() || !ret_pred.is_finite() || !vol_pred.is_finite() {
            return SignalDecision {
                target_weight: 0.0,
                reason: TradeReason::CircuitBreakerTrip,
                breaker_status: CircuitBreakerStatus::Tripped,
            };
        }

        if dir_prob >= self.config.dir_prob_entry_threshold
            && ret_pred > self.config.ret_pred_entry_threshold
        {
            let daily_vol = vol_pred.max(self.config.min_vol_pred_floor);
            let annualized_vol = daily_vol * self.config.trading_days_per_year.sqrt();
            let raw_weight = self.config.target_annual_vol / annualized_vol;
            let target_weight =
                raw_weight.clamp(self.config.min_position_weight, self.config.max_position_weight);

            SignalDecision {
                target_weight,
                reason: TradeReason::SignalRebalance,
                breaker_status: status,
            }
        } else {
            SignalDecision {
                target_weight: 0.0,
                reason: TradeReason::SignalExit,
                breaker_status: status,
            }
        }
    }

    /// Runs deterministic simulation from precomputed `GuardedPrediction`s (one per bar).
    ///
    /// Strict temporal causality (zero look-ahead):
    /// - Signal computed at close of day `t` executes at `bars[t+1].open`.
    /// - Stop-loss on an active position evaluates against `bars[t+1].low`,
    ///   with bearish gaps (`open < stop_price`) filling at `bars[t+1].open` plus slippage.
    pub fn run_with_predictions(
        &self,
        bars: &[AdjustedBar],
        guarded_predictions: &[GuardedPrediction],
    ) -> Result<SimulationResult> {
        if bars.len() != guarded_predictions.len() {
            return Err(QuantError::Validation(format!(
                "bars length ({}) must match guarded_predictions length ({})",
                bars.len(),
                guarded_predictions.len()
            )));
        }

        let mut portfolio = Portfolio::new(self.config.initial_capital);
        let mut trades = Vec::new();
        let mut equity_curve = Vec::with_capacity(bars.len());
        let mut peak_equity = self.config.initial_capital;
        let mut prev_equity = self.config.initial_capital;
        let mut pending_decision: Option<SignalDecision> = None;

        for (idx, (bar, guarded)) in bars.iter().zip(guarded_predictions.iter()).enumerate() {
            let mut stop_loss_triggered = false;

            // 1. Execution at `open` of day t (from decision made at close of day t-1).
            if let Some(decision) = pending_decision.take() {
                if decision.target_weight <= 1e-12 {
                    // Explicit exit / circuit breaker trip always executes at open.
                    if let Some(trade) = portfolio.execute_to_target_weight(
                        bar,
                        0.0,
                        decision.reason,
                        &self.config,
                    ) {
                        trades.push(trade);
                    }
                } else {
                    // Check if an existing position gapped below stop-loss overnight.
                    if let Some(stop_trade) = portfolio.check_open_gap_stop_loss(bar, &self.config)
                    {
                        trades.push(stop_trade);
                        stop_loss_triggered = true;
                    } else if let Some(trade) = portfolio.execute_to_target_weight(
                        bar,
                        decision.target_weight,
                        decision.reason,
                        &self.config,
                    ) {
                        trades.push(trade);
                    }
                }
            } else if let Some(stop_trade) = portfolio.check_open_gap_stop_loss(bar, &self.config) {
                trades.push(stop_trade);
                stop_loss_triggered = true;
            }

            // 2. Intraday stop-loss check against `bar.low` (if still holding a position).
            if !stop_loss_triggered {
                if let Some(stop_trade) = portfolio.check_intraday_stop_loss(bar, &self.config) {
                    trades.push(stop_trade);
                    stop_loss_triggered = true;
                } else {
                    portfolio.update_high_water(bar);
                }
            }

            // 3. Mark-to-market at `bar.close`.
            let equity = portfolio.equity(bar.close);
            if equity > peak_equity {
                peak_equity = equity;
            }
            let drawdown = if peak_equity > 0.0 {
                ((peak_equity - equity) / peak_equity).max(0.0)
            } else {
                0.0
            };
            let daily_return = if idx == 0 || prev_equity <= 0.0 {
                0.0
            } else {
                (equity / prev_equity) - 1.0
            };

            equity_curve.push(EquityPoint {
                timestamp: bar.timestamp,
                date: bar.date,
                cash: portfolio.cash,
                shares: portfolio.shares,
                close_price: bar.close,
                equity,
                position_weight: portfolio.current_weight(bar.close),
                daily_return,
                drawdown,
                breaker_status: guarded.verdict.status,
                stop_loss_triggered,
            });

            prev_equity = equity;

            // 4. Queue signal decision from close of day `t` for `open` of day `t+1`.
            pending_decision = Some(self.decide_target_weight(guarded));
        }

        let metrics = compute_metrics(&equity_curve, &trades, &self.config);
        Ok(SimulationResult {
            start_date: bars.first().map(|b| b.date),
            end_date: bars.last().map(|b| b.date),
            equity_curve,
            trades,
            metrics,
        })
    }

    /// Runs full end-to-end deterministic simulation using `InferenceEngine::predict_window_guarded`.
    pub fn run_with_engine(
        &self,
        engine: &mut InferenceEngine,
        steps: &[MarketStep],
        drift_window: Option<usize>,
    ) -> Result<SimulationResult> {
        let feature_order = engine.manifest().feature_order.clone();
        let window_size = engine.manifest().window_size;
        if window_size == 0 {
            return Err(QuantError::Validation(
                "manifest.window_size must be >= 1".to_string(),
            ));
        }

        let mut feature_window: VecDeque<Vec<f64>> = VecDeque::with_capacity(window_size);
        let mut drift_buffer: VecDeque<Vec<f64>> =
            VecDeque::with_capacity(drift_window.unwrap_or(0));

        let mut bars = Vec::with_capacity(steps.len());
        let mut guarded_predictions = Vec::with_capacity(steps.len());

        for step in steps {
            if !step.is_valid_row {
                continue;
            }

            if feature_window.len() == window_size {
                feature_window.pop_front();
            }
            feature_window.push_back(step.features.clone());

            if let Some(dw) = drift_window {
                if dw > 0 {
                    if drift_buffer.len() == dw {
                        drift_buffer.pop_front();
                    }
                    drift_buffer.push_back(step.features.clone());
                }
            }

            if feature_window.len() < window_size {
                continue;
            }

            let window_slice: Vec<Vec<f64>> = feature_window.iter().cloned().collect();
            let drift_rows: Option<Vec<Vec<f64>>> = drift_window.and_then(|dw| {
                if dw > 0 && drift_buffer.len() >= dw {
                    Some(drift_buffer.iter().cloned().collect())
                } else {
                    None
                }
            });

            let guarded = engine.predict_window_guarded(
                &feature_order,
                &window_slice,
                drift_rows.as_deref(),
            );

            bars.push(step.bar.clone());
            guarded_predictions.push(guarded);
        }

        self.run_with_predictions(&bars, &guarded_predictions)
    }
}

/// Loads feature rows from a versioned Parquet snapshot in exact `feature_order`.
pub fn load_snapshot_parquet(
    parquet_path: impl AsRef<Path>,
    feature_order: &[String],
) -> Result<Vec<SnapshotRow>> {
    let path = parquet_path.as_ref();
    let file = File::open(path).map_err(|e| {
        QuantError::Config(format!(
            "failed to open Parquet snapshot '{}': {e}",
            path.display()
        ))
    })?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| {
        QuantError::Parse(format!(
            "failed to initialize Parquet reader for '{}': {e}",
            path.display()
        ))
    })?;

    let schema = builder.schema().clone();
    let ts_idx = schema.index_of("timestamp").map_err(|e| {
        QuantError::Validation(format!("Parquet snapshot missing 'timestamp' column: {e}"))
    })?;
    let valid_idx = schema.index_of("is_valid_row").map_err(|e| {
        QuantError::Validation(format!(
            "Parquet snapshot missing 'is_valid_row' column: {e}"
        ))
    })?;

    let mut feature_indices = Vec::with_capacity(feature_order.len());
    for feat in feature_order {
        let idx = schema.index_of(feat).map_err(|e| {
            QuantError::Validation(format!(
                "Parquet snapshot missing manifest feature '{feat}': {e}"
            ))
        })?;
        feature_indices.push(idx);
    }

    let reader = builder
        .build()
        .map_err(|e| QuantError::Parse(format!("failed to build Parquet batch reader: {e}")))?;

    let mut rows = Vec::new();
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| QuantError::Parse(format!("failed reading Parquet record batch: {e}")))?;
        let n_rows = batch.num_rows();

        let ts_col = batch.column(ts_idx);
        let valid_col = batch
            .column(valid_idx)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| {
                QuantError::Validation("column 'is_valid_row' is not a BooleanArray".to_string())
            })?;

        for row_idx in 0..n_rows {
            let timestamp = extract_timestamp(ts_col.as_ref(), row_idx)?;
            let is_valid_row = !valid_col.is_null(row_idx) && valid_col.value(row_idx);

            let mut features = Vec::with_capacity(feature_indices.len());
            for &col_idx in &feature_indices {
                let val = extract_numeric_f64(batch.column(col_idx).as_ref(), row_idx)?;
                features.push(val);
            }

            rows.push(SnapshotRow {
                timestamp,
                date: timestamp.date_naive(),
                features,
                is_valid_row,
            });
        }
    }

    rows.sort_by_key(|r| r.timestamp);
    Ok(rows)
}

/// Loads raw OHLCV bars for `ticker` from TimescaleDB `raw_market_ohlcv` and applies
/// split adjustment (`adj_close / close`) to `open/high/low`.
pub async fn load_ohlcv_from_db(database_url: &str, ticker: &str) -> Result<Vec<AdjustedBar>> {
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(database_url)
        .await
        .map_err(|e| QuantError::Database(format!("failed connecting to TimescaleDB: {e}")))?;

    let rows = sqlx::query(
        r#"
        SELECT timestamp, ticker, open, high, low, close, volume, adj_close, source
        FROM raw_market_ohlcv
        WHERE ticker = $1
        ORDER BY timestamp ASC
        "#,
    )
    .bind(ticker)
    .fetch_all(&pool)
    .await
    .map_err(|e| QuantError::Database(format!("failed querying raw_market_ohlcv: {e}")))?;

    let mut adjusted = Vec::with_capacity(rows.len());
    for row in rows {
        let raw = RawMarketBar {
            timestamp: row
                .try_get("timestamp")
                .map_err(|e| QuantError::Database(e.to_string()))?,
            ticker: row
                .try_get("ticker")
                .map_err(|e| QuantError::Database(e.to_string()))?,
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
        adjusted.push(AdjustedBar::from_raw(&raw)?);
    }

    Ok(adjusted)
}

#[derive(Debug, Deserialize)]
struct CsvOhlcvRow {
    timestamp: String,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: i64,
    adj_close: f64,
    #[serde(default)]
    ticker: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

/// Loads raw OHLCV bars from an auxiliary CSV file and applies split adjustment (`adj_close / close`).
pub fn load_ohlcv_from_csv(csv_path: impl AsRef<Path>) -> Result<Vec<AdjustedBar>> {
    let path = csv_path.as_ref();
    let mut reader = csv::Reader::from_path(path).map_err(|e| {
        QuantError::Config(format!(
            "failed to open OHLCV CSV '{}': {e}",
            path.display()
        ))
    })?;

    let mut adjusted = Vec::new();
    for rec in reader.deserialize::<CsvOhlcvRow>() {
        let row = rec.map_err(|e| QuantError::Parse(format!("invalid OHLCV CSV row: {e}")))?;
        let timestamp = parse_flexible_timestamp(&row.timestamp)?;
        let raw = RawMarketBar {
            timestamp,
            ticker: row.ticker.unwrap_or_else(|| "NVDA".to_string()),
            open: row.open,
            high: row.high,
            low: row.low,
            close: row.close,
            volume: row.volume,
            adj_close: row.adj_close,
            source: row.source.unwrap_or_else(|| "csv".to_string()),
        };
        adjusted.push(AdjustedBar::from_raw(&raw)?);
    }

    adjusted.sort_by_key(|b| b.timestamp);
    Ok(adjusted)
}

/// Inner-joins split-adjusted OHLCV bars with snapshot feature rows by trading date,
/// filtering to optional `[start_date, end_date]` inclusive bounds.
pub fn align_market_steps(
    bars: &[AdjustedBar],
    snapshot_rows: &[SnapshotRow],
    start_date: Option<NaiveDate>,
    end_date: Option<NaiveDate>,
) -> Result<Vec<MarketStep>> {
    let bar_map: BTreeMap<NaiveDate, &AdjustedBar> = bars.iter().map(|b| (b.date, b)).collect();
    let mut steps = Vec::new();

    for row in snapshot_rows {
        if let Some(start) = start_date {
            if row.date < start {
                continue;
            }
        }
        if let Some(end) = end_date {
            if row.date > end {
                continue;
            }
        }
        if let Some(&bar) = bar_map.get(&row.date) {
            steps.push(MarketStep {
                bar: bar.clone(),
                features: row.features.clone(),
                is_valid_row: row.is_valid_row,
            });
        }
    }

    if steps.is_empty() {
        return Err(QuantError::Validation(
            "no aligned trading sessions found between OHLCV bars and Parquet snapshot for the requested window"
                .to_string(),
        ));
    }

    Ok(steps)
}

fn extract_timestamp(col: &dyn Array, row_idx: usize) -> Result<DateTime<Utc>> {
    if col.is_null(row_idx) {
        return Err(QuantError::Validation(format!(
            "null timestamp at row {row_idx}"
        )));
    }
    match col.data_type() {
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| QuantError::Parse("failed TimestampMicrosecondArray cast".into()))?;
            DateTime::from_timestamp_micros(arr.value(row_idx))
                .ok_or_else(|| QuantError::Parse("invalid microsecond timestamp".into()))
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .ok_or_else(|| QuantError::Parse("failed TimestampMillisecondArray cast".into()))?;
            DateTime::from_timestamp_millis(arr.value(row_idx))
                .ok_or_else(|| QuantError::Parse("invalid millisecond timestamp".into()))
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .ok_or_else(|| QuantError::Parse("failed TimestampNanosecondArray cast".into()))?;
            Ok(DateTime::from_timestamp_nanos(arr.value(row_idx)))
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .ok_or_else(|| QuantError::Parse("failed TimestampSecondArray cast".into()))?;
            DateTime::from_timestamp(arr.value(row_idx), 0)
                .ok_or_else(|| QuantError::Parse("invalid second timestamp".into()))
        }
        other => Err(QuantError::Validation(format!(
            "unsupported timestamp column type: {other:?}"
        ))),
    }
}

fn extract_numeric_f64(col: &dyn Array, row_idx: usize) -> Result<f64> {
    if col.is_null(row_idx) {
        // Propagate as NaN so CircuitBreaker cleanly trips rather than panicking.
        return Ok(f64::NAN);
    }
    match col.data_type() {
        DataType::Float64 => {
            let arr = col
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| QuantError::Parse("failed Float64Array cast".into()))?;
            Ok(arr.value(row_idx))
        }
        DataType::Float32 => {
            let arr = col
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| QuantError::Parse("failed Float32Array cast".into()))?;
            Ok(f64::from(arr.value(row_idx)))
        }
        DataType::Int32 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| QuantError::Parse("failed Int32Array cast".into()))?;
            Ok(f64::from(arr.value(row_idx)))
        }
        DataType::Int64 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| QuantError::Parse("failed Int64Array cast".into()))?;
            Ok(arr.value(row_idx) as f64)
        }
        DataType::Int16 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int16Array>()
                .ok_or_else(|| QuantError::Parse("failed Int16Array cast".into()))?;
            Ok(f64::from(arr.value(row_idx)))
        }
        other => Err(QuantError::Validation(format!(
            "unsupported numeric feature column type: {other:?}"
        ))),
    }
}

fn parse_flexible_timestamp(raw: &str) -> Result<DateTime<Utc>> {
    let trimmed = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(dt) = DateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S%#z") {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S") {
        return Ok(DateTime::from_naive_utc_and_offset(ndt, Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let ndt = date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse(format!("invalid date '{trimmed}'")))?;
        return Ok(DateTime::from_naive_utc_and_offset(ndt, Utc));
    }
    Err(QuantError::Parse(format!(
        "unrecognized timestamp format '{trimmed}'"
    )))
}
