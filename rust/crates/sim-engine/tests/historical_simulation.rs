use std::path::PathBuf;

use chrono::{Duration, TimeZone, Utc};
use inference_runtime::{
    BreakerReason, CircuitBreakerStatus, CircuitBreakerVerdict, GuardedPrediction, InferenceEngine,
    NonFiniteKind, PredictionOutput,
};
use shared_types::RawMarketBar;
use sim_engine::{
    compute_buy_and_hold, load_snapshot_parquet, AdjustedBar, MarketStep, SimConfig, Simulator,
    TradeReason, TradeSide,
};

fn ts(day_offset: i64) -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2025, 1, 2, 0, 0, 0).unwrap() + Duration::days(day_offset)
}

fn healthy_pred(dir_prob: f32, ret_pred: f32, vol_pred: f32) -> GuardedPrediction {
    GuardedPrediction {
        prediction: Some(PredictionOutput {
            dir_prob,
            ret_pred,
            vol_pred,
        }),
        raw_prediction: Some(PredictionOutput {
            dir_prob,
            ret_pred,
            vol_pred,
        }),
        verdict: CircuitBreakerVerdict::healthy(),
        drift_report: None,
    }
}

fn tripped_pred() -> GuardedPrediction {
    GuardedPrediction {
        prediction: None,
        raw_prediction: None,
        verdict: CircuitBreakerVerdict {
            status: CircuitBreakerStatus::Tripped,
            reasons: vec![BreakerReason::NonFiniteInput {
                step_index: 0,
                feature_name: "nvda_log_ret_1d".to_string(),
                value_kind: NonFiniteKind::NaN,
            }],
        },
        drift_report: None,
    }
}

#[test]
fn split_adjustment_prevents_false_stop_loss_on_10_for_1_split() {
    // Day 0: pre-split raw prices ~1000, adj_close = 100 (factor = 0.1)
    let raw_day0 = RawMarketBar {
        timestamp: ts(0),
        ticker: "NVDA".into(),
        open: 990.0,
        high: 1010.0,
        low: 985.0,
        close: 1000.0,
        volume: 40_000_000,
        adj_close: 100.0,
        source: "test".into(),
    };
    // Day 1: still pre-split
    let raw_day1 = RawMarketBar {
        timestamp: ts(1),
        ticker: "NVDA".into(),
        open: 1000.0,
        high: 1020.0,
        low: 995.0,
        close: 1010.0,
        volume: 40_000_000,
        adj_close: 101.0,
        source: "test".into(),
    };
    // Day 2: 10-for-1 split takes effect! Raw price drops 10x to ~101, adj_close = 101.5 (factor = 1.0)
    let raw_day2 = RawMarketBar {
        timestamp: ts(2),
        ticker: "NVDA".into(),
        open: 101.0,
        high: 103.0,
        low: 100.5,
        close: 101.5,
        volume: 400_000_000,
        adj_close: 101.5,
        source: "test".into(),
    };

    let bars = vec![
        AdjustedBar::from_raw(&raw_day0).unwrap(),
        AdjustedBar::from_raw(&raw_day1).unwrap(),
        AdjustedBar::from_raw(&raw_day2).unwrap(),
    ];

    assert!((bars[0].open - 99.0).abs() < 1e-9);
    assert!((bars[1].open - 100.0).abs() < 1e-9);
    assert!((bars[2].open - 101.0).abs() < 1e-9);

    let cfg = SimConfig {
        commission_bps: 0.0,
        slippage_bps: 0.0,
        stop_loss_pct: 0.08,
        target_annual_vol: 1.0, // full 100% weight
        ..SimConfig::default()
    };
    let sim = Simulator::new(cfg).unwrap();
    let preds = vec![
        healthy_pred(0.70, 0.04, 0.02),
        healthy_pred(0.70, 0.04, 0.02),
        healthy_pred(0.70, 0.04, 0.02),
    ];

    let res = sim.run_with_predictions(&bars, &preds).unwrap();
    assert_eq!(res.metrics.stop_loss_triggers, 0);
    assert_eq!(res.trades.len(), 1);
    assert_eq!(res.trades[0].side, TradeSide::Buy);
    assert!((res.metrics.final_equity - 101_500.0).abs() < 1e-6);
}

#[test]
fn stop_loss_intraday_vs_bearish_gap_execution() {
    // Test 1: Intraday stop-loss hit (open >= stop, low <= stop) -> fills at stop * (1 - slippage)
    let cfg = SimConfig {
        initial_capital: 100_000.0,
        commission_bps: 0.0,
        slippage_bps: 10.0, // 0.10%
        stop_loss_pct: 0.10,
        target_annual_vol: 1.0,
        ..SimConfig::default()
    };
    let sim = Simulator::new(cfg.clone()).unwrap();

    let bars_intraday = vec![
        AdjustedBar::new_adjusted(ts(0), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
        // Entry at open=100.0 -> exec = 100.10, stop = 90.09
        AdjustedBar::new_adjusted(ts(1), 100.0, 102.0, 95.0, 100.0, 1000).unwrap(),
        // Open 96.0 (> 90.09), Low 85.0 (<= 90.09) -> fills at stop 90.09 * (1 - 0.001)
        AdjustedBar::new_adjusted(ts(2), 96.0, 97.0, 85.0, 88.0, 1000).unwrap(),
    ];
    let preds = vec![
        healthy_pred(0.75, 0.05, 0.02),
        healthy_pred(0.75, 0.05, 0.02),
        healthy_pred(0.75, 0.05, 0.02),
    ];

    let res_intraday = sim.run_with_predictions(&bars_intraday, &preds).unwrap();
    assert_eq!(res_intraday.metrics.stop_loss_triggers, 1);
    let stop_trade = res_intraday
        .trades
        .iter()
        .find(|t| t.reason == TradeReason::StopLoss)
        .unwrap();
    let expected_stop_ref = 100.0 * 1.001 * 0.90;
    assert!((stop_trade.reference_price - expected_stop_ref).abs() < 1e-9);
    assert!((stop_trade.execution_price - expected_stop_ref * 0.999).abs() < 1e-9);
    assert!(res_intraday.equity_curve[2].stop_loss_triggered);
    assert_eq!(res_intraday.equity_curve[2].shares, 0.0);

    // Test 2: Bearish gap below stop-loss (open < stop) -> fills at open * (1 - slippage)
    let bars_gap = vec![
        AdjustedBar::new_adjusted(ts(0), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
        AdjustedBar::new_adjusted(ts(1), 100.0, 102.0, 95.0, 100.0, 1000).unwrap(),
        // Gap down to open=80.0 (< 90.09) -> must fill at 80.0 * (1 - 0.001) = 79.92, NOT 90.09!
        AdjustedBar::new_adjusted(ts(2), 80.0, 85.0, 78.0, 82.0, 1000).unwrap(),
    ];
    let res_gap = sim.run_with_predictions(&bars_gap, &preds).unwrap();
    assert_eq!(res_gap.metrics.stop_loss_triggers, 1);
    let gap_trade = res_gap
        .trades
        .iter()
        .find(|t| t.reason == TradeReason::StopLoss)
        .unwrap();
    assert!((gap_trade.reference_price - 80.0).abs() < 1e-9);
    assert!((gap_trade.execution_price - 80.0 * 0.999).abs() < 1e-9);
    assert_eq!(res_gap.equity_curve[2].shares, 0.0);
}

#[test]
fn circuit_breaker_trip_forces_flat_to_cash_and_vol_targeting_scales_weight() {
    let cfg = SimConfig {
        initial_capital: 100_000.0,
        commission_bps: 0.0,
        slippage_bps: 0.0,
        target_annual_vol: 0.25,
        rebalance_band: 0.01,
        ..SimConfig::default()
    };
    let sim = Simulator::new(cfg).unwrap();

    let bars = vec![
        AdjustedBar::new_adjusted(ts(0), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
        AdjustedBar::new_adjusted(ts(1), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
        AdjustedBar::new_adjusted(ts(2), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
        AdjustedBar::new_adjusted(ts(3), 100.0, 101.0, 99.0, 100.0, 1000).unwrap(),
    ];

    // Day 0: high vol_pred = 0.0315 (~50% annualized) -> target weight ~0.50 on Day 1 open
    // Day 1: Tripped -> must liquidate 100% to cash on Day 2 open
    let preds = vec![
        healthy_pred(0.80, 0.05, 0.031_497_04),
        tripped_pred(),
        healthy_pred(0.40, -0.02, 0.02),
        healthy_pred(0.40, -0.02, 0.02),
    ];

    let res = sim.run_with_predictions(&bars, &preds).unwrap();

    // Day 0: no prior signal -> 100% cash
    assert_eq!(res.equity_curve[0].shares, 0.0);
    // Day 1: vol-targeted weight ~0.50
    assert!((res.equity_curve[1].position_weight - 0.50).abs() < 0.01);
    // Day 2: liquidated to 100% cash due to Day 1 CircuitBreaker::Tripped
    assert_eq!(res.equity_curve[2].shares, 0.0);
    assert_eq!(res.equity_curve[2].position_weight, 0.0);
    assert_eq!(res.metrics.circuit_breaker_trips, 1);
    assert!(res
        .trades
        .iter()
        .any(|t| t.reason == TradeReason::CircuitBreakerTrip && t.side == TradeSide::Sell));
}

#[test]
fn end_to_end_snapshot_v1_0_with_champion_v1_0_0_is_deterministic() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let model_dir = repo_root.join("artifacts/models/v1.0");
    let snapshot_path = repo_root.join("artifacts/snapshots/features_v1.0_2026-12.parquet");

    let mut engine = InferenceEngine::from_dir(&model_dir).expect("load Champion v1.0.0 ONNX");
    let feature_order = engine.manifest().feature_order.clone();
    let rows = load_snapshot_parquet(&snapshot_path, &feature_order).expect("load v1.0 parquet");

    // Reconstruct split-adjusted synthetic price path from `nvda_log_ret_1d` on last 126 valid rows
    // so this integration test is self-contained and offline-reproducible.
    let valid_rows: Vec<_> = rows.into_iter().filter(|r| r.is_valid_row).collect();
    let slice = &valid_rows[valid_rows.len() - 126..];

    let mut price = 100.0_f64;
    let mut steps = Vec::with_capacity(slice.len());
    for row in slice {
        let log_ret = row.features[0]; // nvda_log_ret_1d
        let prev_price = price;
        price = (prev_price * log_ret.exp()).max(1.0);
        let open = prev_price;
        let high = open.max(price) * 1.01;
        let low = open.min(price) * 0.99;
        let bar = AdjustedBar::new_adjusted(row.timestamp, open, high, low, price, 10_000_000)
            .expect("valid synthetic adjusted bar");
        steps.push(MarketStep {
            bar,
            features: row.features.clone(),
            is_valid_row: row.is_valid_row,
        });
    }

    let cfg = SimConfig::default();
    let sim = Simulator::new(cfg.clone()).unwrap();

    let run1 = sim.run_with_engine(&mut engine, &steps, None).unwrap();
    let run2 = sim.run_with_engine(&mut engine, &steps, None).unwrap();

    // Determinism check: identical metrics and equity curve
    assert_eq!(run1.metrics, run2.metrics);
    assert_eq!(run1.equity_curve.len(), 126);

    // Long-Only + Cash invariants across every single day
    for pt in &run1.equity_curve {
        assert!(pt.cash >= -1e-9, "cash must never go negative: {}", pt.cash);
        assert!(pt.shares >= 0.0, "shares must never be short: {}", pt.shares);
        assert!(
            (-1e-9..=1.0 + 1e-9).contains(&pt.position_weight),
            "position weight out of [0, 1]: {}",
            pt.position_weight
        );
        assert!(pt.equity.is_finite() && pt.equity > 0.0);
    }

    // Benchmark comparison over exact same bars
    let bars: Vec<_> = steps.iter().map(|s| s.bar.clone()).collect();
    let bh = compute_buy_and_hold(&bars, &cfg);
    assert_eq!(bh.equity_curve.len(), run1.equity_curve.len());
    assert!(bh.metrics.sharpe_ratio.is_finite());
    assert!(bh.metrics.max_drawdown >= 0.0);
    assert!(run1.metrics.sharpe_ratio.is_finite());
    assert!(run1.metrics.calmar_ratio.is_finite());
}
