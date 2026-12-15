use std::path::PathBuf;
use std::time::Duration;

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPoolOptions;
use sqlx::Row;

use inference_runtime::{
    CircuitBreakerConfig, CircuitBreakerStatus, DriftReport, GuardedPrediction, InferenceEngine,
};
use shared_types::AppConfig;
use sim_engine::{
    align_market_steps, compute_buy_and_hold, load_ohlcv_from_csv, load_ohlcv_from_db,
    load_snapshot_parquet, SimConfig, SimulationResult, Simulator,
};

/// Default last date of the historical snapshot used to train Champion `v1.0.0`.
pub const DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF: &str = "2026-12-11";

/// Connection health state for TimescaleDB.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DbHealthStatus {
    Connected,
    Unavailable(String),
    NotConfigured,
}

impl DbHealthStatus {
    pub fn is_connected(&self) -> bool {
        matches!(self, Self::Connected)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Connected => "CONNECTED",
            Self::Unavailable(_) => "OFFLINE",
            Self::NotConfigured => "NO DB URL",
        }
    }
}

/// Single row from `pipeline_audit_log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineAuditEntry {
    pub run_id: String,
    pub module: String,
    pub status: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub rows_processed: i64,
    pub missing_rows_count: i64,
    pub anomalies_count: usize,
    pub message: String,
}

/// Latest model signal, circuit breaker verdict, and KS/PSI drift diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailySignalSnapshot {
    pub signal_date: NaiveDate,
    pub close_price: Option<f64>,
    pub target_weight: f64,
    pub guarded: GuardedPrediction,
    pub drift_report: Option<DriftReport>,
    pub breaker_config: CircuitBreakerConfig,
}

/// Paper-trading strategy result paired with its Buy & Hold NVDA benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioSnapshot {
    pub strategy: SimulationResult,
    pub buy_and_hold: SimulationResult,
    pub in_sample_overlap: bool,
    pub in_sample_cutoff: NaiveDate,
}

/// Complete immutable snapshot rendered by `tui-monitor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorSnapshot {
    pub loaded_at: DateTime<Utc>,
    pub model_version: String,
    pub feature_set_version: String,
    pub window_size: usize,
    pub db_status: DbHealthStatus,
    pub audit_logs: Vec<PipelineAuditEntry>,
    pub signal: Option<DailySignalSnapshot>,
    pub portfolio: Option<PortfolioSnapshot>,
    pub notices: Vec<String>,
}

impl MonitorSnapshot {
    pub fn breaker_status(&self) -> CircuitBreakerStatus {
        self.signal
            .as_ref()
            .map(|s| s.guarded.verdict.status)
            .unwrap_or(CircuitBreakerStatus::Warning)
    }
}

/// Configuration for loading TUI data from TimescaleDB, Parquet, and ONNX artifacts.
#[derive(Debug, Clone)]
pub struct MonitorDataConfig {
    pub snapshot_path: PathBuf,
    pub model_dir: PathBuf,
    pub ohlcv_path: Option<PathBuf>,
    pub database_url: Option<String>,
    pub start_date: Option<NaiveDate>,
    pub end_date: Option<NaiveDate>,
    pub in_sample_cutoff: NaiveDate,
    pub drift_window: usize,
    pub audit_limit: i64,
    pub db_connect_timeout_secs: u64,
    pub sim_config: SimConfig,
}

impl Default for MonitorDataConfig {
    fn default() -> Self {
        let cutoff = NaiveDate::parse_from_str(DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF, "%Y-%m-%d")
            .unwrap_or_else(|_| NaiveDate::from_ymd_opt(2026, 12, 11).unwrap());
        Self {
            snapshot_path: PathBuf::from("artifacts/snapshots/features_v1.0_2026-12.parquet"),
            model_dir: PathBuf::from("artifacts/models/v1.0"),
            ohlcv_path: None,
            database_url: None,
            start_date: None,
            end_date: None,
            in_sample_cutoff: cutoff,
            drift_window: 60,
            audit_limit: 50,
            db_connect_timeout_secs: 3,
            sim_config: SimConfig::default(),
        }
    }
}

/// Loads all monitor panels gracefully. Never panics or aborts when TimescaleDB is down.
pub async fn load_monitor_snapshot(config: &MonitorDataConfig) -> MonitorSnapshot {
    let loaded_at = Utc::now();
    let mut notices = Vec::new();

    // 1. Resolve database URL without crashing if `.env` or `DATABASE_URL` is absent.
    let resolved_db_url = match &config.database_url {
        Some(url) if !url.trim().is_empty() => Some(url.clone()),
        _ => AppConfig::from_env().ok().map(|cfg| cfg.database_url),
    };

    // 2. Query `pipeline_audit_log` from TimescaleDB with short timeout.
    let (db_status, audit_logs) = match &resolved_db_url {
        Some(db_url) => fetch_pipeline_audit_logs(
            db_url,
            config.audit_limit,
            Duration::from_secs(config.db_connect_timeout_secs.max(1)),
        )
        .await,
        None => {
            notices.push(
                "DATABASE_URL no configurado; panel de auditoría en modo offline.".to_string(),
            );
            (DbHealthStatus::NotConfigured, Vec::new())
        }
    };

    if let DbHealthStatus::Unavailable(ref reason) = db_status {
        notices.push(format!("TimescaleDB no disponible: {reason}"));
    }

    // 3. Load ONNX model & manifest.
    let mut engine = match InferenceEngine::from_dir(&config.model_dir) {
        Ok(engine) => engine,
        Err(err) => {
            notices.push(format!("No se pudo cargar modelo ONNX: {err}"));
            return MonitorSnapshot {
                loaded_at,
                model_version: "unavailable".to_string(),
                feature_set_version: "unknown".to_string(),
                window_size: 0,
                db_status,
                audit_logs,
                signal: None,
                portfolio: None,
                notices,
            };
        }
    };

    let model_version = engine.manifest().model_version.clone();
    let feature_set_version = engine.manifest().feature_set_version.clone();
    let window_size = engine.manifest().window_size;
    let feature_order = engine.manifest().feature_order.clone();
    let breaker_config = engine.circuit_breaker().config().clone();

    // 4. Load Parquet feature snapshot.
    let snapshot_rows = match load_snapshot_parquet(&config.snapshot_path, &feature_order) {
        Ok(rows) => rows,
        Err(err) => {
            notices.push(format!("No se pudo cargar snapshot Parquet: {err}"));
            return MonitorSnapshot {
                loaded_at,
                model_version,
                feature_set_version,
                window_size,
                db_status,
                audit_logs,
                signal: None,
                portfolio: None,
                notices,
            };
        }
    };

    let simulator = match Simulator::new(config.sim_config.clone()) {
        Ok(sim) => sim,
        Err(err) => {
            notices.push(format!("Configuración de simulador inválida: {err}"));
            return MonitorSnapshot {
                loaded_at,
                model_version,
                feature_set_version,
                window_size,
                db_status,
                audit_logs,
                signal: None,
                portfolio: None,
                notices,
            };
        }
    };

    // 5. Compute latest daily signal + KS/PSI drift directly from Parquet valid rows
    //    (works even when TimescaleDB is offline).
    let valid_rows: Vec<_> = snapshot_rows
        .iter()
        .filter(|r| r.is_valid_row)
        .filter(|r| config.start_date.is_none_or(|s| r.date >= s))
        .filter(|r| config.end_date.is_none_or(|e| r.date <= e))
        .collect();

    let mut signal = if valid_rows.len() >= window_size && window_size > 0 {
        let window_start = valid_rows.len() - window_size;
        let window_slice: Vec<Vec<f64>> = valid_rows[window_start..]
            .iter()
            .map(|r| r.features.clone())
            .collect();

        let drift_rows: Option<Vec<Vec<f64>>> = if config.drift_window > 0 {
            let drift_len = config.drift_window.min(valid_rows.len());
            let drift_start = valid_rows.len() - drift_len;
            Some(
                valid_rows[drift_start..]
                    .iter()
                    .map(|r| r.features.clone())
                    .collect(),
            )
        } else {
            None
        };

        let guarded = engine.predict_window_guarded(
            &feature_order,
            &window_slice,
            drift_rows.as_deref(),
        );
        let decision = simulator.decide_target_weight(&guarded);
        let drift_report = guarded.drift_report.clone();
        let signal_date = valid_rows[valid_rows.len() - 1].date;

        Some(DailySignalSnapshot {
            signal_date,
            close_price: None,
            target_weight: decision.target_weight,
            guarded,
            drift_report,
            breaker_config,
        })
    } else {
        notices.push(format!(
            "Filas válidas insuficientes ({}) para ventana W={window_size}.",
            valid_rows.len()
        ));
        None
    };

    // 6. Load split-adjusted OHLCV bars (CSV override or TimescaleDB if connected) and run simulation.
    let ohlcv_bars = if let Some(csv_path) = &config.ohlcv_path {
        match load_ohlcv_from_csv(csv_path) {
            Ok(bars) => Some(bars),
            Err(err) => {
                notices.push(format!("Error leyendo OHLCV CSV: {err}"));
                None
            }
        }
    } else if db_status.is_connected() {
        if let Some(db_url) = &resolved_db_url {
            match load_ohlcv_from_db(db_url, "NVDA").await {
                Ok(bars) => Some(bars),
                Err(err) => {
                    notices.push(format!("Error cargando raw_market_ohlcv: {err}"));
                    None
                }
            }
        } else {
            None
        }
    } else {
        notices.push(
            "Curva de capital en espera: requiere TimescaleDB o --ohlcv-path.".to_string(),
        );
        None
    };

    let portfolio = if let Some(bars) = ohlcv_bars {
        match align_market_steps(&bars, &snapshot_rows, config.start_date, config.end_date) {
            Ok(steps) => {
                // Align historical simulation with `sim-engine` defaults (`drift_window = None`)
                // so bar-by-bar KS/PSI against the recent training baseline does not trip the
                // Circuit Breaker on older historical regimes. Recent KS/PSI drift is evaluated
                // in step 5 above for the Signals & Drift tab.
                match simulator.run_with_engine(&mut engine, &steps, None) {
                    Ok(strategy) => {
                        let sim_bars: Vec<_> = steps
                            .iter()
                            .filter(|s| s.is_valid_row)
                            .skip(window_size.saturating_sub(1))
                            .map(|s| s.bar.clone())
                            .collect();
                        let buy_and_hold = compute_buy_and_hold(&sim_bars, &config.sim_config);

                        if let (Some(sig), Some(last_pt)) =
                            (signal.as_mut(), strategy.equity_curve.last())
                        {
                            sig.close_price = Some(last_pt.close_price);
                        }

                        let in_sample_overlap = strategy
                            .start_date
                            .is_some_and(|start| start <= config.in_sample_cutoff);

                        Some(PortfolioSnapshot {
                            strategy,
                            buy_and_hold,
                            in_sample_overlap,
                            in_sample_cutoff: config.in_sample_cutoff,
                        })
                    }
                    Err(err) => {
                        notices.push(format!("Error ejecutando simulación: {err}"));
                        None
                    }
                }
            }
            Err(err) => {
                notices.push(format!("Error alineando OHLCV y snapshot: {err}"));
                None
            }
        }
    } else {
        None
    };

    MonitorSnapshot {
        loaded_at,
        model_version,
        feature_set_version,
        window_size,
        db_status,
        audit_logs,
        signal,
        portfolio,
        notices,
    }
}

async fn fetch_pipeline_audit_logs(
    database_url: &str,
    limit: i64,
    timeout: Duration,
) -> (DbHealthStatus, Vec<PipelineAuditEntry>) {
    let pool = match PgPoolOptions::new()
        .max_connections(2)
        .acquire_timeout(timeout)
        .connect(database_url)
        .await
    {
        Ok(pool) => pool,
        Err(err) => {
            return (
                DbHealthStatus::Unavailable(compact_error(&err.to_string())),
                Vec::new(),
            );
        }
    };

    let query_result = sqlx::query(
        r#"
        SELECT
            run_id::text AS run_id,
            module,
            status,
            started_at,
            finished_at,
            COALESCE(rows_processed, 0) AS rows_processed,
            COALESCE(missing_rows_count, 0) AS missing_rows_count,
            anomalies_detected,
            COALESCE(message, '') AS message
        FROM pipeline_audit_log
        ORDER BY COALESCE(finished_at, started_at) DESC, started_at DESC
        LIMIT $1
        "#,
    )
    .bind(limit.max(1))
    .fetch_all(&pool)
    .await;

    let rows = match query_result {
        Ok(rows) => rows,
        Err(err) => {
            return (
                DbHealthStatus::Unavailable(compact_error(&err.to_string())),
                Vec::new(),
            );
        }
    };

    let mut entries = Vec::with_capacity(rows.len());
    for row in rows {
        let anomalies_val: Option<serde_json::Value> = row.try_get("anomalies_detected").ok();
        let anomalies_count = anomalies_val
            .and_then(|v| v.as_array().map(Vec::len))
            .unwrap_or(0);

        entries.push(PipelineAuditEntry {
            run_id: row.try_get("run_id").unwrap_or_default(),
            module: row.try_get("module").unwrap_or_else(|_| "unknown".into()),
            status: row.try_get("status").unwrap_or_else(|_| "unknown".into()),
            started_at: row.try_get("started_at").unwrap_or_else(|_| Utc::now()),
            finished_at: row.try_get("finished_at").ok().flatten(),
            rows_processed: row.try_get("rows_processed").unwrap_or(0),
            missing_rows_count: row.try_get("missing_rows_count").unwrap_or(0),
            anomalies_count,
            message: row.try_get("message").unwrap_or_default(),
        });
    }

    (DbHealthStatus::Connected, entries)
}

fn compact_error(raw: &str) -> String {
    let single_line = raw.lines().next().unwrap_or(raw).trim();
    if single_line.len() > 96 {
        format!("{}...", &single_line[..93])
    } else {
        single_line.to_string()
    }
}
