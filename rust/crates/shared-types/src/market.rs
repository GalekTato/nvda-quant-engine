use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetRole {
    Target,
    Proveedor,
    Competidor,
    Cliente,
    Indice,
}

impl AssetRole {
    pub fn from_db_str(value: &str) -> Option<Self> {
        match value {
            "target" => Some(Self::Target),
            "proveedor" => Some(Self::Proveedor),
            "competidor" => Some(Self::Competidor),
            "cliente" => Some(Self::Cliente),
            "indice" => Some(Self::Indice),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetMetadata {
    pub ticker: String,
    pub name: String,
    pub role: AssetRole,
    pub exchange: Option<String>,
    pub currency: String,
    pub is_active: bool,
}

/// Daily OHLCV bar matching `raw_market_ohlcv` in TimescaleDB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawMarketBar {
    pub timestamp: DateTime<Utc>,
    pub ticker: String,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: i64,
    pub adj_close: f64,
    pub source: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AuditStatus {
    Started,
    Success,
    Warning,
    Failed,
}

impl AuditStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Started => "started",
            Self::Success => "success",
            Self::Warning => "warning",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditAnomaly {
    pub ticker: String,
    pub timestamp: Option<String>,
    pub code: String,
    pub severity: String,
    pub details: String,
}

/// Point-in-Time macroeconomic observation matching `raw_macro_series` in TimescaleDB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawMacroObservation {
    pub observation_date: NaiveDate,
    pub series_id: String,
    pub value: f64,
    pub release_date: NaiveDate,
    pub source: String,
}

/// Point-in-Time fundamental filing / earnings event matching `fundamental_events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FundamentalEvent {
    pub ticker: String,
    pub event_type: String,
    pub fiscal_period: String,
    pub period_end_date: Option<NaiveDate>,
    pub filing_date: NaiveDate,
    pub eps_actual: Option<f64>,
    pub eps_estimate: Option<f64>,
    pub eps_surprise_pct: Option<f64>,
    pub revenue: Option<f64>,
    pub yoy_rev_growth: Option<f64>,
    pub source: String,
    pub raw_payload: serde_json::Value,
}

/// Engineered feature row matching `engineered_features` in TimescaleDB (v1.0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineeredFeatureRow {
    pub timestamp: DateTime<Utc>,
    pub feature_set_version: String,

    // A. Market & Technical NVDA (14 features)
    pub nvda_log_ret_1d: Option<f64>,
    pub nvda_log_ret_5d: Option<f64>,
    pub nvda_log_ret_20d: Option<f64>,
    pub nvda_dist_sma20: Option<f64>,
    pub nvda_dist_sma50: Option<f64>,
    pub nvda_realized_vol_5d: Option<f64>,
    pub nvda_realized_vol_20d: Option<f64>,
    pub nvda_atr_norm_14d: Option<f64>,
    pub nvda_garman_klass_vol: Option<f64>,
    pub nvda_rsi_14: Option<f64>,
    pub nvda_macd_line: Option<f64>,
    pub nvda_macd_hist: Option<f64>,
    pub nvda_bb_pos_20: Option<f64>,
    pub nvda_rel_vol_20d: Option<f64>,

    // B. Semiconductors Ecosystem & Indices (10 features)
    pub tsm_ret_5d: Option<f64>,
    pub asml_ret_5d: Option<f64>,
    pub amd_ret_5d: Option<f64>,
    pub intc_ret_5d: Option<f64>,
    pub msft_ret_5d: Option<f64>,
    pub meta_ret_5d: Option<f64>,
    pub soxx_ret_5d: Option<f64>,
    pub qqq_ret_5d: Option<f64>,
    pub corr_nvda_soxx_20d: Option<f64>,
    pub corr_nvda_qqq_20d: Option<f64>,

    // C. Macroeconomics — FRED & Market (Point-in-Time: release_date <= t)
    pub vix_level: Option<f64>,
    pub vix_chg_5d: Option<f64>,
    pub us10y_level: Option<f64>,
    pub us10y_chg_5d: Option<f64>,
    pub fed_funds_rate: Option<f64>,
    pub cpi_yoy: Option<f64>,

    // D. Fundamentals & Calendar — SEC EDGAR (Point-in-Time: filing_date <= t)
    pub days_to_next_earnings: Option<i32>,
    pub days_since_last_earnings: Option<i32>,
    pub last_eps_surprise_pct: Option<f64>,
    pub last_yoy_rev_growth: Option<f64>,
    pub dow_sin: Option<f64>,
    pub dow_cos: Option<f64>,
    pub month_sin: Option<f64>,
    pub month_cos: Option<f64>,

    // Target variables (t+5; NULL on last 5 trading sessions)
    pub target_dir_5d: Option<i16>,
    pub target_ret_5d: Option<f64>,
    pub target_vol_5d: Option<f64>,

    // Quality control & warm-up (first 50 trading sessions = false)
    pub is_valid_row: bool,
}
