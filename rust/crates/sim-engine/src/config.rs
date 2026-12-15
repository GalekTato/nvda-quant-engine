use serde::{Deserialize, Serialize};
use shared_types::{QuantError, Result};

/// Deterministic configuration for Long-Only + Cash backtesting and paper trading (ADR-007).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    /// Starting cash capital in USD.
    pub initial_capital: f64,
    /// Proportional commission in basis points (e.g. 5.0 = 0.05% of traded notional).
    pub commission_bps: f64,
    /// Adverse execution slippage in basis points applied to fill prices.
    pub slippage_bps: f64,
    /// Target annualized portfolio volatility used by Volatility Targeting (e.g. 0.25 = 25%).
    pub target_annual_vol: f64,
    /// Maximum allowed equity allocation in `[0.0, 1.0]` (Long-Only, no leverage).
    pub max_position_weight: f64,
    /// Minimum allowed equity allocation in `[0.0, max_position_weight]`.
    pub min_position_weight: f64,
    /// Minimum predicted directional probability (`dir_prob`) required to hold a long position.
    pub dir_prob_entry_threshold: f64,
    /// Minimum predicted 5-day log return (`ret_pred`) required to hold a long position.
    pub ret_pred_entry_threshold: f64,
    /// Minimum absolute weight delta required to trigger a rebalance (ignored when exiting to 0.0).
    pub rebalance_band: f64,
    /// Stop-loss fraction below entry (or high-water mark when `trailing_stop == true`), e.g. 0.08 = 8%.
    pub stop_loss_pct: f64,
    /// When `true`, trails the stop price from the highest close/high observed since entry.
    pub trailing_stop: bool,
    /// Lower floor on predicted daily volatility `vol_pred` to prevent division blow-ups.
    pub min_vol_pred_floor: f64,
    /// Annualization factor for daily trading bars (default 252.0).
    pub trading_days_per_year: f64,
    /// Annualized risk-free rate for Sharpe computation (default 0.0).
    pub risk_free_rate_annual: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            initial_capital: 100_000.0,
            commission_bps: 5.0,
            slippage_bps: 5.0,
            target_annual_vol: 0.25,
            max_position_weight: 1.0,
            min_position_weight: 0.0,
            dir_prob_entry_threshold: 0.52,
            ret_pred_entry_threshold: 0.0,
            rebalance_band: 0.05,
            stop_loss_pct: 0.08,
            trailing_stop: false,
            min_vol_pred_floor: 1e-4,
            trading_days_per_year: 252.0,
            risk_free_rate_annual: 0.0,
        }
    }
}

impl SimConfig {
    pub fn commission_rate(&self) -> f64 {
        self.commission_bps / 10_000.0
    }

    pub fn slippage_rate(&self) -> f64 {
        self.slippage_bps / 10_000.0
    }

    /// Validates all configuration bounds to guarantee deterministic, Long-Only execution.
    pub fn validate(&self) -> Result<()> {
        let finite_checks = [
            ("initial_capital", self.initial_capital),
            ("commission_bps", self.commission_bps),
            ("slippage_bps", self.slippage_bps),
            ("target_annual_vol", self.target_annual_vol),
            ("max_position_weight", self.max_position_weight),
            ("min_position_weight", self.min_position_weight),
            ("dir_prob_entry_threshold", self.dir_prob_entry_threshold),
            ("ret_pred_entry_threshold", self.ret_pred_entry_threshold),
            ("rebalance_band", self.rebalance_band),
            ("stop_loss_pct", self.stop_loss_pct),
            ("min_vol_pred_floor", self.min_vol_pred_floor),
            ("trading_days_per_year", self.trading_days_per_year),
            ("risk_free_rate_annual", self.risk_free_rate_annual),
        ];

        for (name, val) in finite_checks {
            if !val.is_finite() {
                return Err(QuantError::Validation(format!(
                    "SimConfig.{name} must be finite, got {val}"
                )));
            }
        }

        if self.initial_capital <= 0.0 {
            return Err(QuantError::Validation(
                "SimConfig.initial_capital must be > 0".to_string(),
            ));
        }
        if self.commission_bps < 0.0 {
            return Err(QuantError::Validation(
                "SimConfig.commission_bps must be >= 0".to_string(),
            ));
        }
        if self.slippage_bps < 0.0 || self.slippage_bps >= 10_000.0 {
            return Err(QuantError::Validation(
                "SimConfig.slippage_bps must be in [0, 10000)".to_string(),
            ));
        }
        if self.target_annual_vol <= 0.0 {
            return Err(QuantError::Validation(
                "SimConfig.target_annual_vol must be > 0".to_string(),
            ));
        }
        if self.min_position_weight < 0.0 || self.max_position_weight > 1.0 {
            return Err(QuantError::Validation(
                "SimConfig position weights must stay within [0.0, 1.0] (Long-Only + Cash)"
                    .to_string(),
            ));
        }
        if self.min_position_weight > self.max_position_weight {
            return Err(QuantError::Validation(
                "SimConfig.min_position_weight cannot exceed max_position_weight".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&self.dir_prob_entry_threshold) {
            return Err(QuantError::Validation(
                "SimConfig.dir_prob_entry_threshold must be in [0.0, 1.0]".to_string(),
            ));
        }
        if self.rebalance_band < 0.0 || self.rebalance_band > 1.0 {
            return Err(QuantError::Validation(
                "SimConfig.rebalance_band must be in [0.0, 1.0]".to_string(),
            ));
        }
        if self.stop_loss_pct <= 0.0 || self.stop_loss_pct >= 1.0 {
            return Err(QuantError::Validation(
                "SimConfig.stop_loss_pct must be in (0.0, 1.0)".to_string(),
            ));
        }
        if self.min_vol_pred_floor <= 0.0 {
            return Err(QuantError::Validation(
                "SimConfig.min_vol_pred_floor must be > 0".to_string(),
            ));
        }
        if self.trading_days_per_year <= 0.0 {
            return Err(QuantError::Validation(
                "SimConfig.trading_days_per_year must be > 0".to_string(),
            ));
        }

        Ok(())
    }
}
