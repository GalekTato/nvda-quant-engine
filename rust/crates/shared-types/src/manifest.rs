use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Contract for `artifacts/models/vX.Y/manifest.json` (DATA_CONTRACTS.md Section 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub model_version: String,
    pub feature_set_version: String,
    pub window_size: usize,
    pub feature_order: Vec<String>,
    pub scaler: ScalerConfig,
    pub drift_baseline: DriftBaseline,
    pub validation_metrics: ValidationMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalerConfig {
    pub scaler_type: String,
    pub center: Vec<f64>,
    pub scale: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftBaseline {
    pub quantiles: HashMap<String, Vec<f64>>,
    pub histogram_edges: HashMap<String, Vec<f64>>,
    pub histogram_probs: HashMap<String, Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub mcc: f64,
    pub mae: f64,
    pub pinball_or_huber: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
}
