use chrono::{DateTime, Utc};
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
