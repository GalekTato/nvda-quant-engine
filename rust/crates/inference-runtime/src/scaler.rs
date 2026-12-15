use std::collections::{HashMap, HashSet};

use shared_types::{ModelManifest, QuantError, Result};

/// Exact Rust counterpart of `sklearn.preprocessing.RobustScaler`.
///
/// Mirrors scikit-learn's `_handle_zeros_in_scale`: any feature whose manifest
/// IQR (`scale`) is `0.0` falls back to an effective scale of `1.0` so constant
/// features never divide by zero or generate `NaN`/`Inf`.
#[derive(Debug, Clone)]
pub struct RobustScaler {
    feature_order: Vec<String>,
    window_size: usize,
    center: Vec<f64>,
    effective_scale: Vec<f64>,
}

impl RobustScaler {
    /// Builds and validates a `RobustScaler` from a deserialized `ModelManifest`.
    pub fn from_manifest(manifest: &ModelManifest) -> Result<Self> {
        if manifest.scaler.scaler_type != "RobustScaler" {
            return Err(QuantError::Validation(format!(
                "unsupported scaler_type '{}'; expected 'RobustScaler'",
                manifest.scaler.scaler_type
            )));
        }
        if manifest.window_size == 0 {
            return Err(QuantError::Validation(
                "manifest window_size must be >= 1".to_string(),
            ));
        }
        if manifest.feature_order.is_empty() {
            return Err(QuantError::Validation(
                "manifest feature_order must not be empty".to_string(),
            ));
        }

        let n_features = manifest.feature_order.len();
        if manifest.scaler.center.len() != n_features {
            return Err(QuantError::Validation(format!(
                "scaler center length ({}) does not match feature_order length ({n_features})",
                manifest.scaler.center.len()
            )));
        }
        if manifest.scaler.scale.len() != n_features {
            return Err(QuantError::Validation(format!(
                "scaler scale length ({}) does not match feature_order length ({n_features})",
                manifest.scaler.scale.len()
            )));
        }

        let mut seen = HashSet::with_capacity(n_features);
        for name in &manifest.feature_order {
            if !seen.insert(name.as_str()) {
                return Err(QuantError::Validation(format!(
                    "duplicate feature name '{name}' in manifest feature_order"
                )));
            }
        }

        let mut effective_scale = Vec::with_capacity(n_features);
        for (idx, name) in manifest.feature_order.iter().enumerate() {
            let c = manifest.scaler.center[idx];
            let s = manifest.scaler.scale[idx];
            if !c.is_finite() {
                return Err(QuantError::Validation(format!(
                    "non-finite scaler center for feature '{name}': {c}"
                )));
            }
            if !s.is_finite() || s < 0.0 {
                return Err(QuantError::Validation(format!(
                    "invalid scaler scale for feature '{name}': {s} (must be finite and >= 0.0)"
                )));
            }
            // Match scikit-learn's RobustScaler zero-scale handling.
            effective_scale.push(if s == 0.0 { 1.0 } else { s });
        }

        Ok(Self {
            feature_order: manifest.feature_order.clone(),
            window_size: manifest.window_size,
            center: manifest.scaler.center.clone(),
            effective_scale,
        })
    }

    pub fn feature_order(&self) -> &[String] {
        &self.feature_order
    }

    pub fn num_features(&self) -> usize {
        self.feature_order.len()
    }

    pub fn window_size(&self) -> usize {
        self.window_size
    }

    pub fn center(&self) -> &[f64] {
        &self.center
    }

    pub fn effective_scale(&self) -> &[f64] {
        &self.effective_scale
    }

    /// Strictly validates that caller-supplied feature names match `manifest.feature_order`
    /// in exact length and order.
    pub fn validate_feature_order(&self, feature_names: &[String]) -> Result<()> {
        if feature_names.len() != self.feature_order.len() {
            return Err(QuantError::Validation(format!(
                "feature_order length mismatch: expected {}, got {}",
                self.feature_order.len(),
                feature_names.len()
            )));
        }
        for (idx, (expected, actual)) in self
            .feature_order
            .iter()
            .zip(feature_names.iter())
            .enumerate()
        {
            if expected != actual {
                return Err(QuantError::Validation(format!(
                    "feature_order mismatch at index {idx}: expected '{expected}', got '{actual}'"
                )));
            }
        }
        Ok(())
    }

    /// Strictly validates that a single temporal window matches `manifest.window_size`
    /// and `manifest.feature_order.len()`.
    pub fn validate_window_shape(&self, window: &[Vec<f64>]) -> Result<()> {
        if window.len() != self.window_size {
            return Err(QuantError::Validation(format!(
                "window_size mismatch: expected {}, got {}",
                self.window_size,
                window.len()
            )));
        }
        let n_features = self.feature_order.len();
        for (step, row) in window.iter().enumerate() {
            if row.len() != n_features {
                return Err(QuantError::Validation(format!(
                    "feature row length mismatch at window step {step}: expected {n_features}, got {}",
                    row.len()
                )));
            }
        }
        Ok(())
    }

    /// Aligns a map of `feature_name -> value` into the exact `manifest.feature_order`,
    /// rejecting missing or unexpected extra features.
    pub fn align_feature_map(&self, values: &HashMap<String, f64>) -> Result<Vec<f64>> {
        if values.len() != self.feature_order.len() {
            let missing: Vec<&str> = self
                .feature_order
                .iter()
                .filter(|k| !values.contains_key(*k))
                .map(String::as_str)
                .collect();
            let extra: Vec<&str> = values
                .keys()
                .filter(|k| !self.feature_order.contains(*k))
                .map(String::as_str)
                .collect();
            return Err(QuantError::Validation(format!(
                "feature map mismatch: missing={missing:?}, unexpected={extra:?}"
            )));
        }

        let mut ordered = Vec::with_capacity(self.feature_order.len());
        for name in &self.feature_order {
            let val = values.get(name).ok_or_else(|| {
                QuantError::Validation(format!("missing required feature '{name}'"))
            })?;
            ordered.push(*val);
        }
        Ok(ordered)
    }

    /// Scales a single ordered row in `f64` precision (identical to scikit-learn).
    pub fn transform_row_f64(&self, row: &[f64]) -> Result<Vec<f64>> {
        if row.len() != self.feature_order.len() {
            return Err(QuantError::Validation(format!(
                "row length mismatch: expected {}, got {}",
                self.feature_order.len(),
                row.len()
            )));
        }
        let mut out = Vec::with_capacity(row.len());
        for (idx, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(QuantError::Validation(format!(
                    "non-finite input value for feature '{}': {val}",
                    self.feature_order[idx]
                )));
            }
            let scaled = (val - self.center[idx]) / self.effective_scale[idx];
            if !scaled.is_finite() {
                return Err(QuantError::Validation(format!(
                    "non-finite scaled f64 value for feature '{}': {scaled}",
                    self.feature_order[idx]
                )));
            }
            out.push(scaled);
        }
        Ok(out)
    }

    /// Validates `feature_order` + `window_size`, scales in `f64`, and converts to
    /// a contiguous row-major `f32` buffer shaped `[1, window_size, num_features]`.
    pub fn transform_window_to_f32(
        &self,
        feature_names: &[String],
        window: &[Vec<f64>],
    ) -> Result<Vec<f32>> {
        self.validate_feature_order(feature_names)?;
        self.validate_window_shape(window)?;

        let mut buffer = Vec::with_capacity(self.window_size * self.feature_order.len());
        self.append_window_f32(window, &mut buffer)?;
        Ok(buffer)
    }

    /// Validates `feature_order` + `window_size` across a batch and produces a
    /// contiguous row-major `f32` buffer shaped `[batch, window_size, num_features]`.
    pub fn transform_batch_to_f32(
        &self,
        feature_names: &[String],
        batch: &[Vec<Vec<f64>>],
    ) -> Result<Vec<f32>> {
        if batch.is_empty() {
            return Err(QuantError::Validation(
                "inference batch must not be empty".to_string(),
            ));
        }
        self.validate_feature_order(feature_names)?;

        let mut buffer =
            Vec::with_capacity(batch.len() * self.window_size * self.feature_order.len());
        for (sample_idx, window) in batch.iter().enumerate() {
            self.validate_window_shape(window).map_err(|err| {
                QuantError::Validation(format!("batch sample {sample_idx}: {err}"))
            })?;
            self.append_window_f32(window, &mut buffer).map_err(|err| {
                QuantError::Validation(format!("batch sample {sample_idx}: {err}"))
            })?;
        }
        Ok(buffer)
    }

    fn append_window_f32(&self, window: &[Vec<f64>], buffer: &mut Vec<f32>) -> Result<()> {
        for (step, row) in window.iter().enumerate() {
            for (idx, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    return Err(QuantError::Validation(format!(
                        "non-finite input at step {step}, feature '{}': {val}",
                        self.feature_order[idx]
                    )));
                }
                let scaled_f64 = (val - self.center[idx]) / self.effective_scale[idx];
                let scaled_f32 = scaled_f64 as f32;
                if !scaled_f32.is_finite() {
                    return Err(QuantError::Validation(format!(
                        "f32 overflow after scaling at step {step}, feature '{}': {scaled_f64}",
                        self.feature_order[idx]
                    )));
                }
                buffer.push(scaled_f32);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use shared_types::{DriftBaseline, ModelManifest, ScalerConfig, ValidationMetrics};

    use super::RobustScaler;

    fn sample_manifest(window_size: usize, scale: Vec<f64>) -> ModelManifest {
        ModelManifest {
            model_version: "v1.0.0".to_string(),
            feature_set_version: "v1.0".to_string(),
            window_size,
            feature_order: vec!["f1".to_string(), "f2".to_string()],
            scaler: ScalerConfig {
                scaler_type: "RobustScaler".to_string(),
                center: vec![10.0, -2.0],
                scale,
            },
            drift_baseline: DriftBaseline {
                quantiles: HashMap::new(),
                histogram_edges: HashMap::new(),
                histogram_probs: HashMap::new(),
            },
            validation_metrics: ValidationMetrics {
                mcc: 0.1,
                mae: 0.05,
                pinball_or_huber: 0.01,
                sharpe: 0.0,
                max_drawdown: 0.0,
            },
        }
    }

    #[test]
    fn zero_scale_falls_back_to_unit_scale_without_nan() {
        let manifest = sample_manifest(1, vec![2.0, 0.0]);
        let scaler = RobustScaler::from_manifest(&manifest).expect("valid manifest");
        assert_eq!(scaler.effective_scale(), &[2.0, 1.0]);

        let names = vec!["f1".to_string(), "f2".to_string()];
        let out = scaler
            .transform_window_to_f32(&names, &[vec![14.0, 3.0]])
            .expect("scaling succeeds");
        assert_eq!(out, vec![2.0_f32, 5.0_f32]);
    }

    #[test]
    fn rejects_wrong_feature_order_and_window_size() {
        let manifest = sample_manifest(2, vec![2.0, 4.0]);
        let scaler = RobustScaler::from_manifest(&manifest).expect("valid manifest");

        let wrong_order = vec!["f2".to_string(), "f1".to_string()];
        assert!(scaler
            .transform_window_to_f32(&wrong_order, &[vec![1.0, 2.0], vec![3.0, 4.0]])
            .is_err());

        let right_order = vec!["f1".to_string(), "f2".to_string()];
        assert!(scaler
            .transform_window_to_f32(&right_order, &[vec![1.0, 2.0]])
            .is_err());
    }

    #[test]
    fn rejects_non_finite_values() {
        let manifest = sample_manifest(1, vec![2.0, 4.0]);
        let scaler = RobustScaler::from_manifest(&manifest).expect("valid manifest");
        let names = vec!["f1".to_string(), "f2".to_string()];

        assert!(scaler
            .transform_window_to_f32(&names, &[vec![f64::NAN, 1.0]])
            .is_err());
        assert!(scaler
            .transform_window_to_f32(&names, &[vec![1.0, f64::INFINITY]])
            .is_err());
    }
}
