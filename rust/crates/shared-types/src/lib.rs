pub mod config;
pub mod error;
pub mod manifest;
pub mod market;

pub use config::AppConfig;
pub use error::{QuantError, Result};
pub use manifest::{DriftBaseline, ModelManifest, ScalerConfig, ValidationMetrics};
pub use market::{
    AssetMetadata, AssetRole, AuditAnomaly, AuditStatus, EngineeredFeatureRow, FundamentalEvent,
    RawMacroObservation, RawMarketBar,
};
