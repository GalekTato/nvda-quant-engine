use serde::{Deserialize, Serialize};

use inference_runtime::CircuitBreakerStatus;

use crate::config::SimConfig;
use crate::portfolio::{
    AdjustedBar, EquityPoint, Portfolio, TradeReason, TradeRecord,
};
use crate::simulator::SimulationResult;

/// Comprehensive risk-adjusted portfolio performance metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerformanceMetrics {
    pub initial_capital: f64,
    pub final_equity: f64,
    pub total_return: f64,
    /// Compound Annual Growth Rate annualized using `trading_days_per_year`.
    pub cagr: f64,
    pub annualized_volatility: f64,
    pub sharpe_ratio: f64,
    /// Non-negative peak-to-trough drawdown fraction in `[0.0, 1.0]`.
    pub max_drawdown: f64,
    /// `cagr / max_drawdown` (0.0 when `max_drawdown == 0.0`).
    pub calmar_ratio: f64,
    /// Total traded notional divided by average portfolio equity.
    pub total_turnover: f64,
    /// Annualized turnover (`total_turnover * trading_days_per_year / n_days`).
    pub annualized_turnover: f64,
    pub total_trades: usize,
    pub stop_loss_triggers: usize,
    pub circuit_breaker_trips: usize,
    pub circuit_breaker_warnings: usize,
    pub total_commissions: f64,
    pub total_slippage_cost: f64,
    pub time_in_market: f64,
    pub win_rate: f64,
    pub trading_days: usize,
}

/// Computes deterministic portfolio metrics from an equity curve and trade ledger.
pub fn compute_metrics(
    equity_curve: &[EquityPoint],
    trades: &[TradeRecord],
    config: &SimConfig,
) -> PerformanceMetrics {
    let trading_days = equity_curve.len();
    let initial_capital = config.initial_capital;

    if trading_days == 0 {
        return PerformanceMetrics {
            initial_capital,
            final_equity: initial_capital,
            total_return: 0.0,
            cagr: 0.0,
            annualized_volatility: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            calmar_ratio: 0.0,
            total_turnover: 0.0,
            annualized_turnover: 0.0,
            total_trades: trades.len(),
            stop_loss_triggers: 0,
            circuit_breaker_trips: 0,
            circuit_breaker_warnings: 0,
            total_commissions: 0.0,
            total_slippage_cost: 0.0,
            time_in_market: 0.0,
            win_rate: 0.0,
            trading_days: 0,
        };
    }

    let final_equity = equity_curve.last().map(|p| p.equity).unwrap_or(initial_capital);
    let total_return = (final_equity / initial_capital) - 1.0;

    let return_periods = trading_days.saturating_sub(1);
    let cagr = if return_periods > 0 && final_equity > 0.0 {
        let years = return_periods as f64 / config.trading_days_per_year;
        (final_equity / initial_capital).powf(1.0 / years) - 1.0
    } else {
        0.0
    };

    // Daily simple returns (skipping day 0 whose return is 0.0 before first session move).
    let daily_returns: Vec<f64> = equity_curve
        .iter()
        .skip(1)
        .map(|p| p.daily_return)
        .collect();

    let (annualized_volatility, sharpe_ratio) = if daily_returns.len() >= 2 {
        let n = daily_returns.len() as f64;
        let mean = daily_returns.iter().sum::<f64>() / n;
        let variance = daily_returns
            .iter()
            .map(|r| {
                let d = r - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        let std_daily = variance.sqrt();
        let ann_vol = std_daily * config.trading_days_per_year.sqrt();
        let rf_daily = config.risk_free_rate_annual / config.trading_days_per_year;
        let sharpe = if std_daily > 1e-12 {
            ((mean - rf_daily) / std_daily) * config.trading_days_per_year.sqrt()
        } else {
            0.0
        };
        (ann_vol, sharpe)
    } else {
        (0.0, 0.0)
    };

    let max_drawdown = equity_curve
        .iter()
        .map(|p| p.drawdown)
        .fold(0.0_f64, f64::max);

    let calmar_ratio = if max_drawdown > 1e-12 {
        cagr / max_drawdown
    } else {
        0.0
    };

    let avg_equity = equity_curve.iter().map(|p| p.equity).sum::<f64>() / (trading_days as f64);
    let total_notional: f64 = trades.iter().map(|t| t.notional).sum();
    let total_turnover = if avg_equity > 0.0 {
        total_notional / avg_equity
    } else {
        0.0
    };
    let annualized_turnover = if return_periods > 0 {
        total_turnover * (config.trading_days_per_year / return_periods as f64)
    } else {
        0.0
    };

    let stop_loss_triggers = trades
        .iter()
        .filter(|t| t.reason == TradeReason::StopLoss)
        .count();
    let circuit_breaker_trips = equity_curve
        .iter()
        .filter(|p| p.breaker_status == CircuitBreakerStatus::Tripped)
        .count();
    let circuit_breaker_warnings = equity_curve
        .iter()
        .filter(|p| p.breaker_status == CircuitBreakerStatus::Warning)
        .count();

    let total_commissions: f64 = trades.iter().map(|t| t.commission).sum();
    let total_slippage_cost: f64 = trades.iter().map(|t| t.slippage_cost).sum();

    let days_in_market = equity_curve.iter().filter(|p| p.shares > 1e-12).count();
    let time_in_market = days_in_market as f64 / trading_days as f64;

    let closed_trades: Vec<f64> = trades.iter().filter_map(|t| t.realized_pnl).collect();
    let win_rate = if closed_trades.is_empty() {
        0.0
    } else {
        let wins = closed_trades.iter().filter(|&&pnl| pnl > 0.0).count();
        wins as f64 / closed_trades.len() as f64
    };

    PerformanceMetrics {
        initial_capital,
        final_equity,
        total_return,
        cagr,
        annualized_volatility,
        sharpe_ratio,
        max_drawdown,
        calmar_ratio,
        total_turnover,
        annualized_turnover,
        total_trades: trades.len(),
        stop_loss_triggers,
        circuit_breaker_trips,
        circuit_breaker_warnings,
        total_commissions,
        total_slippage_cost,
        time_in_market,
        win_rate,
        trading_days,
    }
}

/// Computes a Buy & Hold NVDA benchmark over the exact same bar window,
/// entering at `bars[1].open` (matching the strategy's first $t+1$ execution slot)
/// with the same commission and slippage model.
pub fn compute_buy_and_hold(bars: &[AdjustedBar], config: &SimConfig) -> SimulationResult {
    let mut portfolio = Portfolio::new(config.initial_capital);
    let mut trades = Vec::new();
    let mut equity_curve = Vec::with_capacity(bars.len());
    let mut peak_equity = config.initial_capital;
    let mut prev_equity = config.initial_capital;

    for (idx, bar) in bars.iter().enumerate() {
        // Enter 100% long on the first actionable t+1 open (idx == 1), matching strategy causality.
        if idx == 1 {
            let mut bh_cfg = config.clone();
            bh_cfg.max_position_weight = 1.0;
            bh_cfg.rebalance_band = 0.0;
            if let Some(trade) = portfolio.execute_to_target_weight(
                bar,
                1.0,
                TradeReason::BuyAndHoldEntry,
                &bh_cfg,
            ) {
                trades.push(trade);
            }
        }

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
            breaker_status: CircuitBreakerStatus::Healthy,
            stop_loss_triggered: false,
        });

        prev_equity = equity;
    }

    let metrics = compute_metrics(&equity_curve, &trades, config);
    SimulationResult {
        start_date: bars.first().map(|b| b.date),
        end_date: bars.last().map(|b| b.date),
        equity_curve,
        trades,
        metrics,
    }
}
