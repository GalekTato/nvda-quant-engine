pub mod config;
pub mod metrics;
pub mod portfolio;
pub mod simulator;

pub use config::SimConfig;
pub use metrics::{compute_buy_and_hold, compute_metrics, PerformanceMetrics};
pub use portfolio::{
    AdjustedBar, EquityPoint, Portfolio, TradeReason, TradeRecord, TradeSide,
};
pub use simulator::{
    align_market_steps, load_ohlcv_from_csv, load_ohlcv_from_db, load_snapshot_parquet,
    MarketStep, SignalDecision, SimulationResult, Simulator, SnapshotRow,
};
