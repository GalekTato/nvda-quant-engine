use serde::{Deserialize, Serialize};

use crate::drift::DriftReport;
use crate::engine::PredictionOutput;

/// Classification of non-finite floating-point values for auditable alerts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonFiniteKind {
    NaN,
    PosInf,
    NegInf,
}

impl NonFiniteKind {
    pub fn classify_f64(value: f64) -> Option<Self> {
        if value.is_nan() {
            Some(Self::NaN)
        } else if value.is_infinite() {
            if value.is_sign_positive() {
                Some(Self::PosInf)
            } else {
                Some(Self::NegInf)
            }
        } else {
            None
        }
    }

    pub fn classify_f32(value: f32) -> Option<Self> {
        Self::classify_f64(f64::from(value))
    }
}

/// Deterministic auditable circuit breaker status (ADR-007).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitBreakerStatus {
    /// All input quality, output range, and drift checks passed.
    Healthy,
    /// Moderate drift or soft threshold crossed; execution allowed with audit alert.
    Warning,
    /// Hard breaker tripped; trading signal must be blocked / flat-to-cash.
    Tripped,
}

/// Structured, serializable diagnostic reasons emitted by `CircuitBreaker`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BreakerReason {
    NonFiniteInput {
        step_index: usize,
        feature_name: String,
        value_kind: NonFiniteKind,
    },
    FeatureSchemaMismatch {
        expected_count: usize,
        actual_count: usize,
        detail: String,
    },
    WindowSizeMismatch {
        expected: usize,
        actual: usize,
    },
    InferenceRuntimeFailure {
        message: String,
    },
    NonFiniteOutput {
        output_name: String,
        value_kind: NonFiniteKind,
    },
    OutputOutOfRange {
        output_name: String,
        value: f64,
        min_allowed: f64,
        max_allowed: f64,
    },
    PsiThresholdExceeded {
        feature_name: String,
        psi: f64,
        threshold: f64,
        severe: bool,
    },
    KsThresholdExceeded {
        feature_name: String,
        ks_stat: f64,
        threshold: f64,
        severe: bool,
    },
    DriftRatioExceeded {
        drifted_count: usize,
        total_features: usize,
        ratio: f64,
        max_allowed_ratio: f64,
        severe: bool,
    },
}

/// Configurable thresholds for deterministic input, output, and drift circuit breakers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    /// Allowed bounds for `dir_prob` (includes tiny float32 tolerance around `[0, 1]`).
    pub dir_prob_min: f64,
    pub dir_prob_max: f64,
    /// Allowed bounds for 5-day log return prediction `ret_pred`.
    pub ret_pred_min: f64,
    pub ret_pred_max: f64,
    /// Allowed bounds for 5-day realized volatility prediction `vol_pred`.
    pub vol_pred_min: f64,
    pub vol_pred_max: f64,
    /// PSI threshold that raises a `Warning`.
    pub psi_warning_threshold: f64,
    /// PSI threshold that raises a severe drift alert / `Tripped` (when enabled).
    pub psi_trip_threshold: f64,
    /// KS statistic threshold that raises a `Warning`.
    pub ks_warning_threshold: f64,
    /// KS statistic threshold that raises a severe drift alert / `Tripped` (when enabled).
    pub ks_trip_threshold: f64,
    /// If `true`, any single feature exceeding `psi_trip_threshold` or `ks_trip_threshold`
    /// immediately transitions the verdict to `Tripped`.
    pub trip_on_any_severe_drift: bool,
    /// Maximum fraction of features allowed in warning state before tripping.
    pub max_warning_feature_ratio: f64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            dir_prob_min: -1e-5,
            dir_prob_max: 1.0 + 1e-5,
            ret_pred_min: -1.0,
            ret_pred_max: 1.0,
            vol_pred_min: 1e-6 - 1e-9,
            vol_pred_max: 1.0,
            psi_warning_threshold: 0.10,
            psi_trip_threshold: 0.25,
            ks_warning_threshold: 0.20,
            ks_trip_threshold: 0.35,
            trip_on_any_severe_drift: true,
            max_warning_feature_ratio: 0.35,
        }
    }
}

/// Complete auditable outcome of circuit breaker evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitBreakerVerdict {
    pub status: CircuitBreakerStatus,
    pub reasons: Vec<BreakerReason>,
}

impl CircuitBreakerVerdict {
    pub fn healthy() -> Self {
        Self {
            status: CircuitBreakerStatus::Healthy,
            reasons: Vec::new(),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.status == CircuitBreakerStatus::Healthy
    }

    pub fn is_tripped(&self) -> bool {
        self.status == CircuitBreakerStatus::Tripped
    }

    pub fn allows_execution(&self) -> bool {
        !self.is_tripped()
    }
}

/// Panic-free deterministic circuit breaker evaluator for `inference-runtime`.
#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    config: CircuitBreakerConfig,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new(CircuitBreakerConfig::default())
    }
}

impl CircuitBreaker {
    pub fn new(config: CircuitBreakerConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &CircuitBreakerConfig {
        &self.config
    }

    /// Validates an input feature window before scaling/inference. Never panics.
    pub fn check_input_window(
        &self,
        expected_features: &[String],
        expected_window_size: usize,
        feature_names: &[String],
        window: &[Vec<f64>],
    ) -> CircuitBreakerVerdict {
        let mut status = CircuitBreakerStatus::Healthy;
        let mut reasons = Vec::new();

        if feature_names.len() != expected_features.len() {
            status = CircuitBreakerStatus::Tripped;
            reasons.push(BreakerReason::FeatureSchemaMismatch {
                expected_count: expected_features.len(),
                actual_count: feature_names.len(),
                detail: "feature_names length differs from manifest.feature_order".to_string(),
            });
        } else {
            for (idx, (exp, act)) in expected_features.iter().zip(feature_names.iter()).enumerate()
            {
                if exp != act {
                    status = CircuitBreakerStatus::Tripped;
                    reasons.push(BreakerReason::FeatureSchemaMismatch {
                        expected_count: expected_features.len(),
                        actual_count: feature_names.len(),
                        detail: format!("index {idx}: expected '{exp}', got '{act}'"),
                    });
                    break;
                }
            }
        }

        if window.len() != expected_window_size {
            status = CircuitBreakerStatus::Tripped;
            reasons.push(BreakerReason::WindowSizeMismatch {
                expected: expected_window_size,
                actual: window.len(),
            });
        }

        for (step_idx, row) in window.iter().enumerate() {
            if row.len() != expected_features.len() {
                status = CircuitBreakerStatus::Tripped;
                reasons.push(BreakerReason::FeatureSchemaMismatch {
                    expected_count: expected_features.len(),
                    actual_count: row.len(),
                    detail: format!("window step {step_idx} feature count mismatch"),
                });
            }

            for (col_idx, &val) in row.iter().enumerate() {
                if let Some(kind) = NonFiniteKind::classify_f64(val) {
                    status = CircuitBreakerStatus::Tripped;
                    let feature_name = expected_features
                        .get(col_idx)
                        .cloned()
                        .unwrap_or_else(|| format!("col_{col_idx}"));
                    reasons.push(BreakerReason::NonFiniteInput {
                        step_index: step_idx,
                        feature_name,
                        value_kind: kind,
                    });
                }
            }
        }

        CircuitBreakerVerdict { status, reasons }
    }

    /// Validates raw ONNX outputs `(dir_prob, ret_pred, vol_pred)`. Never panics.
    pub fn check_prediction(&self, pred: PredictionOutput) -> CircuitBreakerVerdict {
        let mut status = CircuitBreakerStatus::Healthy;
        let mut reasons = Vec::new();

        let checks = [
            (
                "dir_prob",
                pred.dir_prob,
                self.config.dir_prob_min,
                self.config.dir_prob_max,
            ),
            (
                "ret_pred",
                pred.ret_pred,
                self.config.ret_pred_min,
                self.config.ret_pred_max,
            ),
            (
                "vol_pred",
                pred.vol_pred,
                self.config.vol_pred_min,
                self.config.vol_pred_max,
            ),
        ];

        for (name, val, min_allowed, max_allowed) in checks {
            if let Some(kind) = NonFiniteKind::classify_f32(val) {
                status = CircuitBreakerStatus::Tripped;
                reasons.push(BreakerReason::NonFiniteOutput {
                    output_name: name.to_string(),
                    value_kind: kind,
                });
                continue;
            }
            let val_f64 = f64::from(val);
            if val_f64 < min_allowed || val_f64 > max_allowed {
                status = CircuitBreakerStatus::Tripped;
                reasons.push(BreakerReason::OutputOutOfRange {
                    output_name: name.to_string(),
                    value: val_f64,
                    min_allowed,
                    max_allowed,
                });
            }
        }

        CircuitBreakerVerdict { status, reasons }
    }

    /// Evaluates a `DriftReport` against KS and PSI thresholds. Never panics.
    pub fn check_drift(&self, report: &DriftReport) -> CircuitBreakerVerdict {
        let mut status = CircuitBreakerStatus::Healthy;
        let mut reasons = Vec::new();
        let mut warning_features = 0usize;
        let mut severe_features = 0usize;

        for metric in &report.features {
            let mut feature_warned = false;
            let mut feature_severe = false;

            if metric.non_finite_count > 0 {
                status = CircuitBreakerStatus::Tripped;
                reasons.push(BreakerReason::NonFiniteInput {
                    step_index: 0,
                    feature_name: metric.feature_name.clone(),
                    value_kind: NonFiniteKind::NaN,
                });
            }

            if !metric.psi.is_finite() || metric.psi >= self.config.psi_trip_threshold {
                feature_severe = true;
                reasons.push(BreakerReason::PsiThresholdExceeded {
                    feature_name: metric.feature_name.clone(),
                    psi: metric.psi,
                    threshold: self.config.psi_trip_threshold,
                    severe: true,
                });
            } else if metric.psi >= self.config.psi_warning_threshold {
                feature_warned = true;
                reasons.push(BreakerReason::PsiThresholdExceeded {
                    feature_name: metric.feature_name.clone(),
                    psi: metric.psi,
                    threshold: self.config.psi_warning_threshold,
                    severe: false,
                });
            }

            if !metric.ks_stat.is_finite() || metric.ks_stat >= self.config.ks_trip_threshold {
                feature_severe = true;
                reasons.push(BreakerReason::KsThresholdExceeded {
                    feature_name: metric.feature_name.clone(),
                    ks_stat: metric.ks_stat,
                    threshold: self.config.ks_trip_threshold,
                    severe: true,
                });
            } else if metric.ks_stat >= self.config.ks_warning_threshold {
                feature_warned = true;
                reasons.push(BreakerReason::KsThresholdExceeded {
                    feature_name: metric.feature_name.clone(),
                    ks_stat: metric.ks_stat,
                    threshold: self.config.ks_warning_threshold,
                    severe: false,
                });
            }

            if feature_severe {
                severe_features += 1;
                warning_features += 1;
            } else if feature_warned {
                warning_features += 1;
            }
        }

        if severe_features > 0 {
            if self.config.trip_on_any_severe_drift {
                status = CircuitBreakerStatus::Tripped;
            } else {
                status = status.max(CircuitBreakerStatus::Warning);
            }
        } else if warning_features > 0 {
            status = status.max(CircuitBreakerStatus::Warning);
        }

        let total = report.features.len();
        if total > 0 {
            let ratio = warning_features as f64 / total as f64;
            if ratio > self.config.max_warning_feature_ratio {
                status = CircuitBreakerStatus::Tripped;
                reasons.push(BreakerReason::DriftRatioExceeded {
                    drifted_count: warning_features,
                    total_features: total,
                    ratio,
                    max_allowed_ratio: self.config.max_warning_feature_ratio,
                    severe: true,
                });
            }
        }

        CircuitBreakerVerdict { status, reasons }
    }

    /// Merges multiple verdicts keeping the highest severity and all diagnostic reasons.
    pub fn combine(verdicts: &[CircuitBreakerVerdict]) -> CircuitBreakerVerdict {
        let mut status = CircuitBreakerStatus::Healthy;
        let mut reasons = Vec::new();
        for v in verdicts {
            if v.status > status {
                status = v.status;
            }
            reasons.extend(v.reasons.iter().cloned());
        }
        CircuitBreakerVerdict { status, reasons }
    }
}

#[cfg(test)]
mod tests {
    use crate::drift::{DriftReport, FeatureDriftMetrics};
    use crate::engine::PredictionOutput;

    use super::{
        BreakerReason, CircuitBreaker, CircuitBreakerConfig, CircuitBreakerStatus, NonFiniteKind,
    };

    #[test]
    fn detects_nan_and_inf_inputs_without_panicking() {
        let cb = CircuitBreaker::default();
        let expected = vec!["f1".to_string(), "f2".to_string()];
        let verdict = cb.check_input_window(
            &expected,
            1,
            &expected,
            &[vec![f64::NAN, f64::NEG_INFINITY]],
        );

        assert_eq!(verdict.status, CircuitBreakerStatus::Tripped);
        assert!(!verdict.allows_execution());
        assert!(verdict.reasons.contains(&BreakerReason::NonFiniteInput {
            step_index: 0,
            feature_name: "f1".to_string(),
            value_kind: NonFiniteKind::NaN,
        }));
        assert!(verdict.reasons.contains(&BreakerReason::NonFiniteInput {
            step_index: 0,
            feature_name: "f2".to_string(),
            value_kind: NonFiniteKind::NegInf,
        }));
    }

    #[test]
    fn detects_out_of_range_and_non_finite_outputs() {
        let cb = CircuitBreaker::default();
        let bad_pred = PredictionOutput {
            dir_prob: 1.25,
            ret_pred: f32::INFINITY,
            vol_pred: -0.01,
        };
        let verdict = cb.check_prediction(bad_pred);

        assert_eq!(verdict.status, CircuitBreakerStatus::Tripped);
        assert_eq!(verdict.reasons.len(), 3);
    }

    #[test]
    fn distinguishes_warning_and_severe_drift() {
        let cb = CircuitBreaker::new(CircuitBreakerConfig::default());

        let warn_report = DriftReport {
            features: vec![
                FeatureDriftMetrics {
                    feature_name: "f1".to_string(),
                    psi: 0.15,
                    ks_stat: 0.12,
                    ks_p_value: 0.3,
                    sample_size: 100,
                    non_finite_count: 0,
                },
                FeatureDriftMetrics {
                    feature_name: "f2".to_string(),
                    psi: 0.02,
                    ks_stat: 0.05,
                    ks_p_value: 0.9,
                    sample_size: 100,
                    non_finite_count: 0,
                },
                FeatureDriftMetrics {
                    feature_name: "f3".to_string(),
                    psi: 0.01,
                    ks_stat: 0.04,
                    ks_p_value: 0.95,
                    sample_size: 100,
                    non_finite_count: 0,
                },
            ],
            sample_size: 100,
            max_psi: 0.15,
            max_ks: 0.12,
            mean_psi: 0.06,
            mean_ks: 0.07,
        };

        let warn_verdict = cb.check_drift(&warn_report);
        assert_eq!(warn_verdict.status, CircuitBreakerStatus::Warning);
        assert!(warn_verdict.allows_execution());

        let trip_report = DriftReport {
            features: vec![FeatureDriftMetrics {
                feature_name: "f1".to_string(),
                psi: 0.42,
                ks_stat: 0.50,
                ks_p_value: 1e-8,
                sample_size: 100,
                non_finite_count: 0,
            }],
            sample_size: 100,
            max_psi: 0.42,
            max_ks: 0.50,
            mean_psi: 0.42,
            mean_ks: 0.50,
        };
        let trip_verdict = cb.check_drift(&trip_report);
        assert_eq!(trip_verdict.status, CircuitBreakerStatus::Tripped);
        assert!(!trip_verdict.allows_execution());
    }
}
