use serde::{Deserialize, Serialize};
use shared_types::{ModelManifest, QuantError, Result};

/// Quantile probability levels stored by `python/src/model_exporter.py` in `manifest.drift_baseline`.
pub const DRIFT_QUANTILE_LEVELS: [f64; 9] = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99];

const PSI_SMOOTHING_EPS: f64 = 1e-6;

/// Per-feature distributional drift diagnostics comparing live/recent samples
/// against the training baseline stored in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureDriftMetrics {
    pub feature_name: String,
    pub psi: f64,
    pub ks_stat: f64,
    pub ks_p_value: f64,
    pub sample_size: usize,
    pub non_finite_count: usize,
}

/// Aggregated distributional drift report across all model features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub features: Vec<FeatureDriftMetrics>,
    pub sample_size: usize,
    pub max_psi: f64,
    pub max_ks: f64,
    pub mean_psi: f64,
    pub mean_ks: f64,
}

#[derive(Debug, Clone)]
struct FeatureBaseline {
    name: String,
    quantiles: Vec<f64>,
    histogram_edges: Vec<f64>,
    histogram_probs: Vec<f64>,
}

/// Deterministic KS + PSI drift detector backed by `ModelManifest::drift_baseline`.
#[derive(Debug, Clone)]
pub struct DriftDetector {
    feature_order: Vec<String>,
    baselines: Vec<FeatureBaseline>,
}

impl DriftDetector {
    /// Builds and validates the drift detector from `manifest.drift_baseline`.
    pub fn from_manifest(manifest: &ModelManifest) -> Result<Self> {
        if manifest.feature_order.is_empty() {
            return Err(QuantError::Validation(
                "cannot initialize DriftDetector with empty feature_order".to_string(),
            ));
        }

        let mut baselines = Vec::with_capacity(manifest.feature_order.len());
        for name in &manifest.feature_order {
            let quantiles = manifest
                .drift_baseline
                .quantiles
                .get(name)
                .ok_or_else(|| {
                    QuantError::Validation(format!(
                        "missing drift_baseline.quantiles for feature '{name}'"
                    ))
                })?
                .clone();

            if quantiles.len() != DRIFT_QUANTILE_LEVELS.len() {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.quantiles for '{name}' must have length {}, got {}",
                    DRIFT_QUANTILE_LEVELS.len(),
                    quantiles.len()
                )));
            }
            if quantiles.iter().any(|v| !v.is_finite()) {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.quantiles for '{name}' contains non-finite values"
                )));
            }
            for pair in quantiles.windows(2) {
                if pair[1] < pair[0] {
                    return Err(QuantError::Validation(format!(
                        "drift_baseline.quantiles for '{name}' is not monotonic"
                    )));
                }
            }

            let histogram_edges = manifest
                .drift_baseline
                .histogram_edges
                .get(name)
                .ok_or_else(|| {
                    QuantError::Validation(format!(
                        "missing drift_baseline.histogram_edges for feature '{name}'"
                    ))
                })?
                .clone();

            let histogram_probs = manifest
                .drift_baseline
                .histogram_probs
                .get(name)
                .ok_or_else(|| {
                    QuantError::Validation(format!(
                        "missing drift_baseline.histogram_probs for feature '{name}'"
                    ))
                })?
                .clone();

            if histogram_edges.len() < 2 {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.histogram_edges for '{name}' must have at least 2 edges"
                )));
            }
            if histogram_probs.len() != histogram_edges.len() - 1 {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.histogram_probs length ({}) must equal edges.len() - 1 ({}) for '{name}'",
                    histogram_probs.len(),
                    histogram_edges.len() - 1
                )));
            }
            if histogram_edges.iter().any(|v| !v.is_finite()) {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.histogram_edges for '{name}' contains non-finite values"
                )));
            }
            for pair in histogram_edges.windows(2) {
                if pair[1] <= pair[0] {
                    return Err(QuantError::Validation(format!(
                        "drift_baseline.histogram_edges for '{name}' must be strictly increasing"
                    )));
                }
            }
            if histogram_probs.iter().any(|p| !p.is_finite() || *p <= 0.0) {
                return Err(QuantError::Validation(format!(
                    "drift_baseline.histogram_probs for '{name}' must be finite and strictly positive"
                )));
            }

            let prob_sum: f64 = histogram_probs.iter().sum();
            let normalized_probs: Vec<f64> = histogram_probs.iter().map(|p| p / prob_sum).collect();

            baselines.push(FeatureBaseline {
                name: name.clone(),
                quantiles,
                histogram_edges,
                histogram_probs: normalized_probs,
            });
        }

        Ok(Self {
            feature_order: manifest.feature_order.clone(),
            baselines,
        })
    }

    pub fn feature_order(&self) -> &[String] {
        &self.feature_order
    }

    /// Evaluates per-feature KS and PSI drift on a batch of raw (unscaled) feature rows.
    ///
    /// Non-finite values inside rows are counted in `FeatureDriftMetrics::non_finite_count`
    /// rather than panicking.
    pub fn evaluate_batch(
        &self,
        feature_names: &[String],
        rows: &[Vec<f64>],
    ) -> Result<DriftReport> {
        if feature_names != self.feature_order.as_slice() {
            return Err(QuantError::Validation(
                "feature_names do not match manifest.feature_order for drift evaluation"
                    .to_string(),
            ));
        }
        if rows.is_empty() {
            return Err(QuantError::Validation(
                "cannot evaluate drift on an empty sample batch".to_string(),
            ));
        }
        let n_features = self.feature_order.len();
        for (row_idx, row) in rows.iter().enumerate() {
            if row.len() != n_features {
                return Err(QuantError::Validation(format!(
                    "drift row {row_idx} length mismatch: expected {n_features}, got {}",
                    row.len()
                )));
            }
        }

        let mut features = Vec::with_capacity(n_features);
        let mut max_psi = 0.0_f64;
        let mut max_ks = 0.0_f64;
        let mut sum_psi = 0.0_f64;
        let mut sum_ks = 0.0_f64;

        for (col_idx, baseline) in self.baselines.iter().enumerate() {
            let mut finite_vals = Vec::with_capacity(rows.len());
            let mut non_finite_count = 0usize;

            for row in rows {
                let v = row[col_idx];
                if v.is_finite() {
                    finite_vals.push(v);
                } else {
                    non_finite_count += 1;
                }
            }

            let (psi, ks_stat, ks_p_value) = if finite_vals.is_empty() {
                (f64::INFINITY, 1.0, 0.0)
            } else {
                let psi = compute_psi(
                    &finite_vals,
                    &baseline.histogram_edges,
                    &baseline.histogram_probs,
                );
                let min_edge = baseline.histogram_edges[0];
                let max_edge = baseline.histogram_edges[baseline.histogram_edges.len() - 1];
                let (ks_stat, ks_p_value) =
                    compute_ks(&finite_vals, &baseline.quantiles, min_edge, max_edge);
                (psi, ks_stat, ks_p_value)
            };

            if psi > max_psi || !psi.is_finite() {
                max_psi = psi;
            }
            if ks_stat > max_ks {
                max_ks = ks_stat;
            }
            sum_psi += psi;
            sum_ks += ks_stat;

            features.push(FeatureDriftMetrics {
                feature_name: baseline.name.clone(),
                psi,
                ks_stat,
                ks_p_value,
                sample_size: finite_vals.len(),
                non_finite_count,
            });
        }

        let denom = n_features as f64;
        Ok(DriftReport {
            features,
            sample_size: rows.len(),
            max_psi,
            max_ks,
            mean_psi: sum_psi / denom,
            mean_ks: sum_ks / denom,
        })
    }
}

/// Computes Population Stability Index (PSI) between `sample` and baseline histogram bins.
pub fn compute_psi(sample: &[f64], edges: &[f64], expected_probs: &[f64]) -> f64 {
    let n_bins = expected_probs.len();
    if sample.is_empty() || n_bins == 0 || edges.len() != n_bins + 1 {
        return f64::INFINITY;
    }

    let mut counts = vec![0.0_f64; n_bins];
    let first_edge = edges[0];
    let last_edge = edges[n_bins];

    for &v in sample {
        if !v.is_finite() {
            continue;
        }
        let bin = if v < first_edge {
            0
        } else if v >= last_edge {
            n_bins - 1
        } else {
            let pos = edges.partition_point(|&e| e <= v);
            pos.saturating_sub(1).min(n_bins - 1)
        };
        counts[bin] += 1.0;
    }

    let total_smoothed: f64 = counts.iter().map(|&c| c + PSI_SMOOTHING_EPS).sum();
    if total_smoothed <= 0.0 {
        return f64::INFINITY;
    }

    let mut psi = 0.0_f64;
    for (&count, &exp_p) in counts.iter().zip(expected_probs.iter()) {
        let actual_p = (count + PSI_SMOOTHING_EPS) / total_smoothed;
        let safe_exp = exp_p.max(1e-12);
        psi += (actual_p - safe_exp) * (actual_p / safe_exp).ln();
    }

    if psi.is_finite() {
        psi.max(0.0)
    } else {
        f64::INFINITY
    }
}

/// Computes the one-sample Kolmogorov-Smirnov statistic `D` and asymptotic p-value
/// against the piecewise-linear reference CDF reconstructed from `(min, quantiles, max)`.
pub fn compute_ks(sample: &[f64], quantiles: &[f64], min_edge: f64, max_edge: f64) -> (f64, f64) {
    if sample.is_empty() || quantiles.len() != DRIFT_QUANTILE_LEVELS.len() {
        return (1.0, 0.0);
    }

    let mut sorted: Vec<f64> = sample.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return (1.0, 0.0);
    }
    sorted.sort_by(f64::total_cmp);

    // Build 11 monotone CDF knots: (min, 0.0), (q_i, p_i), (max, 1.0).
    let mut knots: [(f64, f64); 11] = [(0.0, 0.0); 11];
    let eff_min = min_edge.min(quantiles[0]);
    let eff_max = max_edge.max(quantiles[quantiles.len() - 1]);
    knots[0] = (eff_min, 0.0);
    for (idx, (&q, &p)) in quantiles
        .iter()
        .zip(DRIFT_QUANTILE_LEVELS.iter())
        .enumerate()
    {
        knots[idx + 1] = (q, p);
    }
    knots[10] = (eff_max, 1.0);

    let n = sorted.len() as f64;
    let mut max_d = 0.0_f64;

    for (idx, &x) in sorted.iter().enumerate() {
        let ref_cdf = eval_reference_cdf(&knots, x);
        let emp_hi = (idx + 1) as f64 / n;
        let emp_lo = idx as f64 / n;
        let d_hi = (emp_hi - ref_cdf).abs();
        let d_lo = (ref_cdf - emp_lo).abs();
        max_d = max_d.max(d_hi).max(d_lo);
    }

    let ks_stat = max_d.clamp(0.0, 1.0);
    let p_value = ks_asymptotic_p_value(ks_stat, sorted.len());
    (ks_stat, p_value)
}

fn eval_reference_cdf(knots: &[(f64, f64); 11], x: f64) -> f64 {
    if x < knots[0].0 {
        return 0.0;
    }
    if x >= knots[knots.len() - 1].0 {
        return 1.0;
    }

    // Right-continuous lookup: find first knot strictly greater than `x`.
    let right_idx = knots.partition_point(|&(kx, _)| kx <= x);
    if right_idx == 0 {
        return 0.0;
    }
    if right_idx >= knots.len() {
        return 1.0;
    }

    let (x0, p0) = knots[right_idx - 1];
    let (x1, p1) = knots[right_idx];

    if (x1 - x0).abs() <= f64::EPSILON {
        return p0;
    }
    let t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
    p0 + t * (p1 - p0)
}

/// Stephens' asymptotic Kolmogorov distribution tail probability `P(D_n >= d)`.
fn ks_asymptotic_p_value(d: f64, n: usize) -> f64 {
    if n == 0 || !d.is_finite() {
        return 0.0;
    }
    if d <= 0.0 {
        return 1.0;
    }
    let sqrt_n = (n as f64).sqrt();
    let lambda = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d;
    if lambda <= 0.0 {
        return 1.0;
    }

    let mut sum = 0.0_f64;
    for k in 1..=100 {
        let kf = k as f64;
        let term = (-2.0 * kf * kf * lambda * lambda).exp();
        if k % 2 == 1 {
            sum += term;
        } else {
            sum -= term;
        }
        if term < 1e-12 {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{compute_ks, compute_psi, DRIFT_QUANTILE_LEVELS};

    #[test]
    fn psi_is_near_zero_for_matching_distribution_and_high_for_shifted() {
        let edges: Vec<f64> = (0..=10).map(|i| i as f64).collect();
        let expected_probs = vec![0.1_f64; 10];

        // Uniform sample across [0, 10)
        let matching: Vec<f64> = (0..1000).map(|i| (i as f64 + 0.5) / 100.0).collect();
        let psi_match = compute_psi(&matching, &edges, &expected_probs);
        assert!(
            psi_match < 0.01,
            "expected PSI < 0.01 for matching distribution, got {psi_match}"
        );

        // Heavily shifted sample clustered in top bin
        let shifted: Vec<f64> = (0..1000).map(|i| 9.5 + (i as f64) * 0.01).collect();
        let psi_shift = compute_psi(&shifted, &edges, &expected_probs);
        assert!(
            psi_shift > 1.0,
            "expected PSI > 1.0 for heavily shifted distribution, got {psi_shift}"
        );
    }

    #[test]
    fn ks_detects_distribution_shift_and_handles_ties_without_panic() {
        let quantiles: Vec<f64> = DRIFT_QUANTILE_LEVELS.iter().map(|&p| p * 10.0).collect();

        let matching: Vec<f64> = (0..500).map(|i| (i as f64 + 0.5) / 50.0).collect();
        let (ks_match, p_match) = compute_ks(&matching, &quantiles, 0.0, 10.0);
        assert!(ks_match < 0.05, "expected small KS, got {ks_match}");
        assert!(p_match > 0.1, "expected non-significant p-value, got {p_match}");

        let shifted: Vec<f64> = vec![15.0; 200];
        let (ks_shift, p_shift) = compute_ks(&shifted, &quantiles, 0.0, 10.0);
        assert!((ks_shift - 1.0).abs() < 1e-9);
        assert!(p_shift < 1e-6);

        // Degenerate constant quantiles & NaN inputs must never panic
        let const_q = vec![1.0; 9];
        let (ks_deg, _) = compute_ks(&[f64::NAN, 1.0, 1.0], &const_q, 0.5, 1.5);
        assert!(ks_deg.is_finite());
    }
}
