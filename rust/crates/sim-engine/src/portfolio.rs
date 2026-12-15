use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use shared_types::{QuantError, RawMarketBar, Result};

use inference_runtime::CircuitBreakerStatus;

use crate::config::SimConfig;

const SHARE_EPSILON: f64 = 1e-12;

/// Split-adjusted daily OHLCV bar (`open/high/low` scaled by `adj_close / close`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjustedBar {
    pub timestamp: DateTime<Utc>,
    pub date: NaiveDate,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: i64,
    pub split_factor: f64,
}

impl AdjustedBar {
    /// Builds a split-adjusted bar from a `RawMarketBar` using `factor = adj_close / close`.
    pub fn from_raw(bar: &RawMarketBar) -> Result<Self> {
        let prices = [
            ("open", bar.open),
            ("high", bar.high),
            ("low", bar.low),
            ("close", bar.close),
            ("adj_close", bar.adj_close),
        ];
        for (name, val) in prices {
            if !val.is_finite() || val <= 0.0 {
                return Err(QuantError::Validation(format!(
                    "invalid raw market bar price '{name}'={val} on {}",
                    bar.timestamp.date_naive()
                )));
            }
        }

        let split_factor = bar.adj_close / bar.close;
        if !split_factor.is_finite() || split_factor <= 0.0 {
            return Err(QuantError::Validation(format!(
                "invalid split adjustment factor {split_factor} on {}",
                bar.timestamp.date_naive()
            )));
        }

        let adj_open = bar.open * split_factor;
        let adj_close = bar.adj_close;
        let adj_high = (bar.high * split_factor).max(adj_open).max(adj_close);
        let adj_low = (bar.low * split_factor).min(adj_open).min(adj_close);

        Ok(Self {
            timestamp: bar.timestamp,
            date: bar.timestamp.date_naive(),
            open: adj_open,
            high: adj_high,
            low: adj_low,
            close: adj_close,
            volume: bar.volume,
            split_factor,
        })
    }

    /// Convenience constructor for already split-adjusted synthetic bars in unit tests.
    pub fn new_adjusted(
        timestamp: DateTime<Utc>,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: i64,
    ) -> Result<Self> {
        let raw = RawMarketBar {
            timestamp,
            ticker: "NVDA".to_string(),
            open,
            high,
            low,
            close,
            volume,
            adj_close: close,
            source: "synthetic".to_string(),
        };
        Self::from_raw(&raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TradeSide {
    Buy,
    Sell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TradeReason {
    SignalRebalance,
    SignalExit,
    StopLoss,
    CircuitBreakerTrip,
    BuyAndHoldEntry,
}

/// Auditable record of an executed paper-trading fill.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeRecord {
    pub timestamp: DateTime<Utc>,
    pub date: NaiveDate,
    pub side: TradeSide,
    pub reason: TradeReason,
    pub shares: f64,
    pub reference_price: f64,
    pub execution_price: f64,
    pub notional: f64,
    pub commission: f64,
    pub slippage_cost: f64,
    pub realized_pnl: Option<f64>,
}

/// End-of-day portfolio valuation snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquityPoint {
    pub timestamp: DateTime<Utc>,
    pub date: NaiveDate,
    pub cash: f64,
    pub shares: f64,
    pub close_price: f64,
    pub equity: f64,
    pub position_weight: f64,
    pub daily_return: f64,
    pub drawdown: f64,
    pub breaker_status: CircuitBreakerStatus,
    pub stop_loss_triggered: bool,
}

/// Long-Only + Cash portfolio state with realistic execution and stop-loss tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Portfolio {
    pub cash: f64,
    pub shares: f64,
    pub avg_entry_price: Option<f64>,
    pub high_water_price: Option<f64>,
}

impl Portfolio {
    pub fn new(initial_capital: f64) -> Self {
        Self {
            cash: initial_capital,
            shares: 0.0,
            avg_entry_price: None,
            high_water_price: None,
        }
    }

    pub fn equity(&self, mark_price: f64) -> f64 {
        self.cash + self.shares * mark_price
    }

    pub fn current_weight(&self, mark_price: f64) -> f64 {
        let eq = self.equity(mark_price);
        if eq <= 0.0 {
            0.0
        } else {
            (self.shares * mark_price) / eq
        }
    }

    pub fn has_position(&self) -> bool {
        self.shares > SHARE_EPSILON
    }

    /// Computes the active stop-loss price if currently holding a long position.
    pub fn stop_price(&self, config: &SimConfig) -> Option<f64> {
        if !self.has_position() {
            return None;
        }
        let anchor = if config.trailing_stop {
            self.high_water_price.or(self.avg_entry_price)
        } else {
            self.avg_entry_price
        };
        anchor.map(|p| p * (1.0 - config.stop_loss_pct))
    }

    /// Updates trailing high-water mark after a bar completes without stopping out.
    pub fn update_high_water(&mut self, bar: &AdjustedBar) {
        if self.has_position() {
            let candidate = bar.high.max(bar.close);
            self.high_water_price = Some(match self.high_water_price {
                Some(prev) => prev.max(candidate),
                None => candidate,
            });
        }
    }

    /// Checks whether an existing long position gapped below its stop-loss at `bar.open`.
    /// If so, liquidates 100% at `bar.open` with configured slippage and commission.
    pub fn check_open_gap_stop_loss(
        &mut self,
        bar: &AdjustedBar,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let stop = self.stop_price(config)?;
        if bar.open < stop {
            self.liquidate_at_reference(bar, bar.open, TradeReason::StopLoss, config)
        } else {
            None
        }
    }

    /// Evaluates stop-loss against `bar.low` of $t+1$.
    /// If a bearish gap occurred (`bar.open < stop`), executes at `bar.open`; otherwise at `stop`.
    /// Configured slippage and commission are always applied.
    pub fn check_intraday_stop_loss(
        &mut self,
        bar: &AdjustedBar,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let stop = self.stop_price(config)?;
        if bar.low <= stop {
            let reference_price = if bar.open < stop { bar.open } else { stop };
            self.liquidate_at_reference(bar, reference_price, TradeReason::StopLoss, config)
        } else {
            None
        }
    }

    /// Rebalances the portfolio toward `target_weight` at `bar.open` (of $t+1$).
    pub fn execute_to_target_weight(
        &mut self,
        bar: &AdjustedBar,
        target_weight: f64,
        reason: TradeReason,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let equity_at_open = self.equity(bar.open);
        if equity_at_open <= 0.0 || !bar.open.is_finite() || bar.open <= 0.0 {
            return None;
        }

        let clamped_target = target_weight.clamp(0.0, config.max_position_weight);

        // Full exit to cash ignores the rebalance band.
        if clamped_target <= SHARE_EPSILON {
            if self.has_position() {
                return self.liquidate_at_reference(bar, bar.open, reason, config);
            }
            return None;
        }

        let current_weight = self.current_weight(bar.open);
        if (clamped_target - current_weight).abs() < config.rebalance_band {
            return None;
        }

        let target_value = clamped_target * equity_at_open;
        let current_value = self.shares * bar.open;
        let delta_value = target_value - current_value;

        if delta_value > 0.0 {
            self.buy_notional(bar, delta_value, reason, config)
        } else if delta_value < 0.0 {
            let shares_to_sell = ((-delta_value) / bar.open).min(self.shares);
            self.sell_shares(bar, shares_to_sell, bar.open, reason, config)
        } else {
            None
        }
    }

    fn buy_notional(
        &mut self,
        bar: &AdjustedBar,
        desired_value: f64,
        reason: TradeReason,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let slippage_rate = config.slippage_rate();
        let commission_rate = config.commission_rate();
        let reference_price = bar.open;
        let execution_price = reference_price * (1.0 + slippage_rate);
        if execution_price <= 0.0 || self.cash <= 0.0 {
            return None;
        }

        let max_affordable_shares = self.cash / (execution_price * (1.0 + commission_rate));
        let desired_shares = desired_value / execution_price;
        let shares_to_buy = desired_shares.min(max_affordable_shares);
        if shares_to_buy <= SHARE_EPSILON {
            return None;
        }

        let notional = shares_to_buy * execution_price;
        let commission = notional * commission_rate;
        let total_cost = notional + commission;
        let slippage_cost = shares_to_buy * (execution_price - reference_price);

        let prev_shares = self.shares;
        let prev_cost_basis = prev_shares * self.avg_entry_price.unwrap_or(execution_price);
        let new_shares = prev_shares + shares_to_buy;

        self.cash = (self.cash - total_cost).max(0.0);
        self.shares = new_shares;
        self.avg_entry_price = Some((prev_cost_basis + notional) / new_shares);
        self.high_water_price = Some(match self.high_water_price {
            Some(prev) => prev.max(execution_price),
            None => execution_price,
        });

        Some(TradeRecord {
            timestamp: bar.timestamp,
            date: bar.date,
            side: TradeSide::Buy,
            reason,
            shares: shares_to_buy,
            reference_price,
            execution_price,
            notional,
            commission,
            slippage_cost,
            realized_pnl: None,
        })
    }

    fn liquidate_at_reference(
        &mut self,
        bar: &AdjustedBar,
        reference_price: f64,
        reason: TradeReason,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let all_shares = self.shares;
        self.sell_shares(bar, all_shares, reference_price, reason, config)
    }

    fn sell_shares(
        &mut self,
        bar: &AdjustedBar,
        shares_requested: f64,
        reference_price: f64,
        reason: TradeReason,
        config: &SimConfig,
    ) -> Option<TradeRecord> {
        let shares_to_sell = shares_requested.min(self.shares);
        if shares_to_sell <= SHARE_EPSILON {
            return None;
        }

        let slippage_rate = config.slippage_rate();
        let commission_rate = config.commission_rate();
        let execution_price = reference_price * (1.0 - slippage_rate);
        let notional = shares_to_sell * execution_price;
        let commission = notional * commission_rate;
        let slippage_cost = shares_to_sell * (reference_price - execution_price);

        let entry_price = self.avg_entry_price.unwrap_or(execution_price);
        let realized_pnl = shares_to_sell * (execution_price - entry_price) - commission;

        self.cash += notional - commission;
        self.shares -= shares_to_sell;

        if self.shares <= SHARE_EPSILON {
            self.shares = 0.0;
            self.avg_entry_price = None;
            self.high_water_price = None;
        }

        Some(TradeRecord {
            timestamp: bar.timestamp,
            date: bar.date,
            side: TradeSide::Sell,
            reason,
            shares: shares_to_sell,
            reference_price,
            execution_price,
            notional,
            commission,
            slippage_cost,
            realized_pnl: Some(realized_pnl),
        })
    }
}
