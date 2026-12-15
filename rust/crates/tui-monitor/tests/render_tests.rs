use chrono::{DateTime, NaiveDate, Utc};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::Terminal;

use inference_runtime::{
    BreakerReason, CircuitBreakerConfig, CircuitBreakerStatus, CircuitBreakerVerdict, DriftReport,
    FeatureDriftMetrics, GuardedPrediction, PredictionOutput,
};
use sim_engine::{
    compute_metrics, EquityPoint, SimConfig, SimulationResult, TradeReason, TradeRecord, TradeSide,
};
use tui_monitor::theme;
use tui_monitor::{
    ui, ActiveTab, AppAction, AppState, DailySignalSnapshot, DbHealthStatus, MonitorSnapshot,
    PipelineAuditEntry, PortfolioSnapshot,
};

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn buffer_to_string(buf: &Buffer) -> String {
    let area = buf.area();
    let mut out = String::new();
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

fn sample_portfolio() -> PortfolioSnapshot {
    let cfg = SimConfig::default();
    let d1 = NaiveDate::from_ymd_opt(2026, 12, 9).unwrap();
    let d2 = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
    let d3 = NaiveDate::from_ymd_opt(2026, 12, 11).unwrap();

    let ts = |d: NaiveDate| DateTime::<Utc>::from_naive_utc_and_offset(d.and_hms_opt(0, 0, 0).unwrap(), Utc);

    let strat_curve = vec![
        EquityPoint {
            timestamp: ts(d1),
            date: d1,
            cash: 100_000.0,
            shares: 0.0,
            close_price: 130.0,
            equity: 100_000.0,
            position_weight: 0.0,
            daily_return: 0.0,
            drawdown: 0.0,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
        EquityPoint {
            timestamp: ts(d2),
            date: d2,
            cash: 40_000.0,
            shares: 450.0,
            close_price: 136.0,
            equity: 101_200.0,
            position_weight: 0.60,
            daily_return: 0.012,
            drawdown: 0.0,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
        EquityPoint {
            timestamp: ts(d3),
            date: d3,
            cash: 103_500.0,
            shares: 0.0,
            close_price: 140.0,
            equity: 103_500.0,
            position_weight: 0.0,
            daily_return: 0.0227,
            drawdown: 0.0,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
    ];

    let trades = vec![
        TradeRecord {
            timestamp: ts(d2),
            date: d2,
            side: TradeSide::Buy,
            reason: TradeReason::SignalRebalance,
            shares: 450.0,
            reference_price: 133.0,
            execution_price: 133.0665,
            notional: 59_879.925,
            commission: 29.94,
            slippage_cost: 29.925,
            realized_pnl: None,
        },
        TradeRecord {
            timestamp: ts(d3),
            date: d3,
            side: TradeSide::Sell,
            reason: TradeReason::StopLoss,
            shares: 450.0,
            reference_price: 138.0,
            execution_price: 137.931,
            notional: 62_068.95,
            commission: 31.03,
            slippage_cost: 31.05,
            realized_pnl: Some(2_157.99),
        },
    ];

    let bh_curve = vec![
        EquityPoint {
            timestamp: ts(d1),
            date: d1,
            cash: 100_000.0,
            shares: 0.0,
            close_price: 130.0,
            equity: 100_000.0,
            position_weight: 0.0,
            daily_return: 0.0,
            drawdown: 0.0,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
        EquityPoint {
            timestamp: ts(d2),
            date: d2,
            cash: 0.0,
            shares: 750.0,
            close_price: 136.0,
            equity: 102_000.0,
            position_weight: 1.0,
            daily_return: 0.02,
            drawdown: 0.0,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
        EquityPoint {
            timestamp: ts(d3),
            date: d3,
            cash: 0.0,
            shares: 750.0,
            close_price: 134.0,
            equity: 100_500.0,
            position_weight: 1.0,
            daily_return: -0.0147,
            drawdown: 0.0147,
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        },
    ];

    let strat_metrics = compute_metrics(&strat_curve, &trades, &cfg);
    let bh_metrics = compute_metrics(&bh_curve, &[], &cfg);

    PortfolioSnapshot {
        strategy: SimulationResult {
            start_date: Some(d1),
            end_date: Some(d3),
            equity_curve: strat_curve,
            trades,
            metrics: strat_metrics,
        },
        buy_and_hold: SimulationResult {
            start_date: Some(d1),
            end_date: Some(d3),
            equity_curve: bh_curve,
            trades: Vec::new(),
            metrics: bh_metrics,
        },
        in_sample_overlap: true,
        in_sample_cutoff: d3,
    }
}

fn sample_snapshot(status: CircuitBreakerStatus, db_status: DbHealthStatus) -> MonitorSnapshot {
    let d3 = NaiveDate::from_ymd_opt(2026, 12, 11).unwrap();
    let now = DateTime::<Utc>::from_naive_utc_and_offset(d3.and_hms_opt(22, 15, 0).unwrap(), Utc);

    let reasons = match status {
        CircuitBreakerStatus::Healthy => Vec::new(),
        CircuitBreakerStatus::Warning => vec![BreakerReason::PsiThresholdExceeded {
            feature_name: "vix_level".to_string(),
            psi: 0.16,
            threshold: 0.10,
            severe: false,
        }],
        CircuitBreakerStatus::Tripped => vec![
            BreakerReason::PsiThresholdExceeded {
                feature_name: "nvda_realized_vol_5d".to_string(),
                psi: 0.41,
                threshold: 0.25,
                severe: true,
            },
            BreakerReason::KsThresholdExceeded {
                feature_name: "vix_level".to_string(),
                ks_stat: 0.24,
                threshold: 0.20,
                severe: false,
            },
        ],
    };

    let drift_report = DriftReport {
        features: vec![
            FeatureDriftMetrics {
                feature_name: "nvda_realized_vol_5d".to_string(),
                psi: 0.41,
                ks_stat: 0.39,
                ks_p_value: 0.0002,
                sample_size: 60,
                non_finite_count: 0,
            },
            FeatureDriftMetrics {
                feature_name: "vix_level".to_string(),
                psi: 0.16,
                ks_stat: 0.24,
                ks_p_value: 0.0410,
                sample_size: 60,
                non_finite_count: 0,
            },
            FeatureDriftMetrics {
                feature_name: "nvda_rsi_14".to_string(),
                psi: 0.03,
                ks_stat: 0.07,
                ks_p_value: 0.8900,
                sample_size: 60,
                non_finite_count: 0,
            },
        ],
        sample_size: 60,
        max_psi: 0.41,
        max_ks: 0.39,
        mean_psi: 0.20,
        mean_ks: 0.23,
    };

    let pred = PredictionOutput {
        dir_prob: 0.642,
        ret_pred: 0.0315,
        vol_pred: 0.021,
    };

    let guarded = GuardedPrediction {
        prediction: if status == CircuitBreakerStatus::Tripped {
            None
        } else {
            Some(pred)
        },
        raw_prediction: Some(pred),
        verdict: CircuitBreakerVerdict { status, reasons },
        drift_report: Some(drift_report.clone()),
    };

    let audit_logs = if db_status.is_connected() {
        vec![
            PipelineAuditEntry {
                run_id: "run-1".to_string(),
                module: "ingest-core".to_string(),
                status: "success".to_string(),
                started_at: now,
                finished_at: Some(now),
                rows_processed: 1450,
                missing_rows_count: 0,
                anomalies_count: 0,
                message: "OK".to_string(),
            },
            PipelineAuditEntry {
                run_id: "run-2".to_string(),
                module: "feature-engine".to_string(),
                status: "warning".to_string(),
                started_at: now,
                finished_at: Some(now),
                rows_processed: 2954,
                missing_rows_count: 1,
                anomalies_count: 1,
                message: "minor gap".to_string(),
            },
        ]
    } else {
        Vec::new()
    };

    MonitorSnapshot {
        loaded_at: now,
        model_version: "v1.0.0".to_string(),
        feature_set_version: "v1.0".to_string(),
        window_size: 20,
        db_status: db_status.clone(),
        audit_logs,
        signal: Some(DailySignalSnapshot {
            signal_date: d3,
            close_price: Some(140.0),
            target_weight: if status == CircuitBreakerStatus::Tripped {
                0.0
            } else {
                0.75
            },
            guarded,
            drift_report: Some(drift_report),
            breaker_config: CircuitBreakerConfig::default(),
        }),
        portfolio: if db_status.is_connected() {
            Some(sample_portfolio())
        } else {
            None
        },
        notices: Vec::new(),
    }
}

#[test]
fn overview_renders_with_catppuccin_latte_palette_and_expected_sections() {
    let snapshot = sample_snapshot(CircuitBreakerStatus::Healthy, DbHealthStatus::Connected);
    let app = AppState::new(snapshot);

    let backend = TestBackend::new(120, 36);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| ui::render(f, &app)).unwrap();

    let buf = terminal.backend().buffer();
    let rendered = buffer_to_string(buf);

    assert!(rendered.contains("NVDA QUANT ENGINE"));
    assert!(rendered.contains("v1.0.0"));
    assert!(rendered.contains("DB: CONNECTED"));
    assert!(rendered.contains("CB: HEALTHY"));
    assert!(rendered.contains("ingest-core"));
    assert!(rendered.contains("64.20%"));
    assert!(rendered.contains("Sharpe Ratio"));
    assert!(rendered.contains("[q/Esc] Salir"));

    // Verify explicit Catppuccin Latte backgrounds (Mantle on header/footer, Base on body).
    assert_eq!(buf[(0, 0)].bg, theme::MANTLE);
    assert_eq!(buf[(0, 35)].bg, theme::MANTLE);
    assert_eq!(buf[(1, 4)].bg, theme::BASE);
}

#[test]
fn signals_and_drift_tab_renders_tripped_breaker_and_feature_drift_table() {
    let snapshot = sample_snapshot(CircuitBreakerStatus::Tripped, DbHealthStatus::Connected);
    let mut app = AppState::new(snapshot);
    assert_eq!(app.handle_key(key(KeyCode::Char('2'))), AppAction::None);
    assert_eq!(app.active_tab, ActiveTab::SignalsAndDrift);

    let backend = TestBackend::new(120, 36);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| ui::render(f, &app)).unwrap();

    let rendered = buffer_to_string(terminal.backend().buffer());
    assert!(rendered.contains("CB: TRIPPED"));
    assert!(rendered.contains("TRIPPED"));
    assert!(rendered.contains("nvda_realized_vol_5d"));
    assert!(rendered.contains("SEVERE"));
    assert!(rendered.contains("WARNING"));
    assert!(rendered.contains("OK"));
}

#[test]
fn portfolio_and_audit_tab_renders_trades_and_audit_history() {
    let snapshot = sample_snapshot(CircuitBreakerStatus::Warning, DbHealthStatus::Connected);
    let mut app = AppState::new(snapshot);
    assert_eq!(app.handle_key(key(KeyCode::Char('3'))), AppAction::None);
    assert_eq!(app.active_tab, ActiveTab::PortfolioAndAudit);

    let backend = TestBackend::new(120, 36);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| ui::render(f, &app)).unwrap();

    let rendered = buffer_to_string(terminal.backend().buffer());
    assert!(rendered.contains("Últimas Operaciones"));
    assert!(rendered.contains("StopLoss"));
    assert!(rendered.contains("BUY"));
    assert!(rendered.contains("SELL"));
    assert!(rendered.contains("feature-engine"));
}

#[test]
fn offline_timescaledb_renders_gracefully_at_compact_terminal_size() {
    let snapshot = sample_snapshot(
        CircuitBreakerStatus::Healthy,
        DbHealthStatus::Unavailable("connection refused".to_string()),
    );
    let app = AppState::new(snapshot);

    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| ui::render(f, &app)).unwrap();

    let rendered = buffer_to_string(terminal.backend().buffer());
    assert!(rendered.contains("DB: OFFLINE"));
    assert!(rendered.contains("OFFLINE"));
    assert!(rendered.contains("connection"));
    assert!(rendered.contains("refused"));
    assert!(rendered.contains("Simulación no disponible"));
}

#[test]
fn navigation_scroll_reload_and_quit_keybindings_work() {
    let snapshot = sample_snapshot(CircuitBreakerStatus::Healthy, DbHealthStatus::Connected);
    let mut app = AppState::new(snapshot);

    assert_eq!(app.active_tab, ActiveTab::Overview);
    assert_eq!(app.handle_key(key(KeyCode::Tab)), AppAction::None);
    assert_eq!(app.active_tab, ActiveTab::SignalsAndDrift);

    assert_eq!(app.handle_key(key(KeyCode::Char('j'))), AppAction::None);
    assert_eq!(app.drift_scroll, 1);
    assert_eq!(app.handle_key(key(KeyCode::Char('k'))), AppAction::None);
    assert_eq!(app.drift_scroll, 0);

    assert_eq!(app.handle_key(key(KeyCode::Tab)), AppAction::None);
    assert_eq!(app.active_tab, ActiveTab::PortfolioAndAudit);
    assert_eq!(app.handle_key(key(KeyCode::BackTab)), AppAction::None);
    assert_eq!(app.active_tab, ActiveTab::SignalsAndDrift);

    assert_eq!(app.handle_key(key(KeyCode::Char('r'))), AppAction::Reload);
    assert_eq!(app.handle_key(key(KeyCode::Esc)), AppAction::Quit);
    assert!(app.should_quit);
}
