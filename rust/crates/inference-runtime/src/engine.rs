use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use shared_types::{ModelManifest, QuantError, Result};

use crate::circuit_breaker::{
    BreakerReason, CircuitBreaker, CircuitBreakerStatus, CircuitBreakerVerdict,
};
use crate::drift::{DriftDetector, DriftReport};
use crate::scaler::RobustScaler;

const EXPECTED_INPUT_NAME: &str = "features";
const EXPECTED_OUTPUT_NAMES: [&str; 3] = ["dir_prob", "ret_pred", "vol_pred"];

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_ENV_INIT_LOCK: Mutex<()> = Mutex::new(());

fn shared_ort_environment() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let _guard = ORT_ENV_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("nvda-quant-engine")
        .build()
        .map_err(|e| QuantError::Config(format!("failed to initialize ONNX Runtime env: {e}")))?;
    let _ = ORT_ENV.set(env);
    ORT_ENV.get().ok_or_else(|| {
        QuantError::Config("failed to store initialized ONNX Runtime environment".to_string())
    })
}

/// Multi-task t+5 prediction vector emitted by the unified ONNX interface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PredictionOutput {
    /// Probability that `adj_close[t+5] > adj_close[t]`, in `[0, 1]`.
    pub dir_prob: f32,
    /// Predicted 5-day cumulative log return `ln(adj_close[t+5] / adj_close[t])`.
    pub ret_pred: f32,
    /// Predicted 5-day realized daily return volatility, clipped `>= 1e-6`.
    pub vol_pred: f32,
}

/// Auditable result of a circuit-breaker-guarded inference call.
///
/// `prediction` is `Some` only when inference succeeded and `verdict.allows_execution()`
/// is `true`. `raw_prediction` preserves the unblocked model output for audit logs if
/// inference ran before a post-inference or drift breaker tripped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardedPrediction {
    pub prediction: Option<PredictionOutput>,
    pub raw_prediction: Option<PredictionOutput>,
    pub verdict: CircuitBreakerVerdict,
    pub drift_report: Option<DriftReport>,
}

/// Deterministic Rust ONNX Runtime inference engine for NVDA Quant Engine (ADR-004).
pub struct InferenceEngine {
    manifest: ModelManifest,
    scaler: RobustScaler,
    drift_detector: DriftDetector,
    circuit_breaker: CircuitBreaker,
    session: Session,
}

impl InferenceEngine {
    /// Loads `model.onnx` and `manifest.json` from a model artifact directory
    /// (e.g. `artifacts/models/v1.0`).
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        Self::from_paths(dir.join("model.onnx"), dir.join("manifest.json"))
    }

    /// Loads an ONNX model and its matching `manifest.json` from explicit paths.
    pub fn from_paths(
        onnx_path: impl AsRef<Path>,
        manifest_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let manifest_raw = fs::read_to_string(manifest_path.as_ref()).map_err(|e| {
            QuantError::Config(format!(
                "failed to read manifest '{}': {e}",
                manifest_path.as_ref().display()
            ))
        })?;
        let manifest: ModelManifest = serde_json::from_str(&manifest_raw)?;

        let scaler = RobustScaler::from_manifest(&manifest)?;
        let drift_detector = DriftDetector::from_manifest(&manifest)?;

        let env = shared_ort_environment()?;
        let session = Session::builder(env)
            .map_err(|e| QuantError::Config(format!("failed to create ONNX session builder: {e}")))?
            .with_intra_threads(1)
            .map_err(|e| QuantError::Config(format!("failed to configure ONNX threads: {e}")))?
            .commit_from_file(onnx_path.as_ref())
            .map_err(|e| {
                QuantError::Config(format!(
                    "failed to load ONNX model '{}': {e}",
                    onnx_path.as_ref().display()
                ))
            })?;

        validate_onnx_io_contract(&session)?;

        Ok(Self {
            manifest,
            scaler,
            drift_detector,
            circuit_breaker: CircuitBreaker::default(),
            session,
        })
    }

    /// Replaces the default `CircuitBreaker` thresholds.
    pub fn with_circuit_breaker(mut self, circuit_breaker: CircuitBreaker) -> Self {
        self.circuit_breaker = circuit_breaker;
        self
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn scaler(&self) -> &RobustScaler {
        &self.scaler
    }

    pub fn drift_detector(&self) -> &DriftDetector {
        &self.drift_detector
    }

    pub fn circuit_breaker(&self) -> &CircuitBreaker {
        &self.circuit_breaker
    }

    /// Convenience helper for `window_size == 1` models (e.g. Champion `BM-02`).
    pub fn predict_row(
        &mut self,
        feature_names: &[String],
        row: &[f64],
    ) -> Result<PredictionOutput> {
        if self.manifest.window_size != 1 {
            return Err(QuantError::Validation(format!(
                "predict_row requires window_size == 1, but model expects window_size == {}",
                self.manifest.window_size
            )));
        }
        self.predict_window(feature_names, &[row.to_vec()])
    }

    /// Scales and runs ONNX inference for a single `[window_size, num_features]` sample.
    pub fn predict_window(
        &mut self,
        feature_names: &[String],
        window: &[Vec<f64>],
    ) -> Result<PredictionOutput> {
        let mut outputs = self.predict_batch(feature_names, &[window.to_vec()])?;
        outputs.pop().ok_or_else(|| {
            QuantError::Validation("ONNX inference returned empty output batch".to_string())
        })
    }

    /// Scales and runs ONNX inference for a batch `[batch, window_size, num_features]`.
    pub fn predict_batch(
        &mut self,
        feature_names: &[String],
        batch: &[Vec<Vec<f64>>],
    ) -> Result<Vec<PredictionOutput>> {
        let batch_size = batch.len();
        let flat_f32 = self.scaler.transform_batch_to_f32(feature_names, batch)?;
        let shape = [
            batch_size,
            self.scaler.window_size(),
            self.scaler.num_features(),
        ];

        let input_tensor = Tensor::from_array((shape, flat_f32.into_boxed_slice()))
            .map_err(|e| QuantError::Validation(format!("failed to build ONNX tensor: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![EXPECTED_INPUT_NAME => input_tensor])
            .map_err(|e| QuantError::Validation(format!("ONNX runtime execution failed: {e}")))?;

        let dir_vals = extract_output_col(&outputs, "dir_prob", batch_size)?;
        let ret_vals = extract_output_col(&outputs, "ret_pred", batch_size)?;
        let vol_vals = extract_output_col(&outputs, "vol_pred", batch_size)?;

        let mut results = Vec::with_capacity(batch_size);
        for idx in 0..batch_size {
            results.push(PredictionOutput {
                dir_prob: dir_vals[idx],
                ret_pred: ret_vals[idx],
                vol_pred: vol_vals[idx],
            });
        }
        Ok(results)
    }

    /// Runs full pre-inference validation, ONNX execution, optional KS/PSI drift checks,
    /// and post-inference output range checks without ever panicking.
    pub fn predict_window_guarded(
        &mut self,
        feature_names: &[String],
        window: &[Vec<f64>],
        drift_sample_rows: Option<&[Vec<f64>]>,
    ) -> GuardedPrediction {
        let input_verdict = self.circuit_breaker.check_input_window(
            self.scaler.feature_order(),
            self.scaler.window_size(),
            feature_names,
            window,
        );

        let mut verdicts = vec![input_verdict];
        let mut drift_report = None;

        if let Some(sample_rows) = drift_sample_rows {
            match self
                .drift_detector
                .evaluate_batch(feature_names, sample_rows)
            {
                Ok(report) => {
                    verdicts.push(self.circuit_breaker.check_drift(&report));
                    drift_report = Some(report);
                }
                Err(err) => {
                    verdicts.push(CircuitBreakerVerdict {
                        status: CircuitBreakerStatus::Tripped,
                        reasons: vec![BreakerReason::InferenceRuntimeFailure {
                            message: format!("drift evaluation error: {err}"),
                        }],
                    });
                }
            }
        }

        // If input schema or finite checks already tripped, skip ONNX invocation cleanly.
        if verdicts[0].is_tripped() {
            return GuardedPrediction {
                prediction: None,
                raw_prediction: None,
                verdict: CircuitBreaker::combine(&verdicts),
                drift_report,
            };
        }

        match self.predict_window(feature_names, window) {
            Ok(raw_pred) => {
                verdicts.push(self.circuit_breaker.check_prediction(raw_pred));
                let combined = CircuitBreaker::combine(&verdicts);
                let prediction = if combined.allows_execution() {
                    Some(raw_pred)
                } else {
                    None
                };
                GuardedPrediction {
                    prediction,
                    raw_prediction: Some(raw_pred),
                    verdict: combined,
                    drift_report,
                }
            }
            Err(err) => {
                verdicts.push(CircuitBreakerVerdict {
                    status: CircuitBreakerStatus::Tripped,
                    reasons: vec![BreakerReason::InferenceRuntimeFailure {
                        message: err.to_string(),
                    }],
                });
                GuardedPrediction {
                    prediction: None,
                    raw_prediction: None,
                    verdict: CircuitBreaker::combine(&verdicts),
                    drift_report,
                }
            }
        }
    }
}

fn validate_onnx_io_contract(session: &Session) -> Result<()> {
    let inputs: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
    if inputs != [EXPECTED_INPUT_NAME] {
        return Err(QuantError::Validation(format!(
            "ONNX input contract mismatch: expected ['{EXPECTED_INPUT_NAME}'], got {inputs:?}"
        )));
    }

    let outputs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
    if outputs != EXPECTED_OUTPUT_NAMES {
        return Err(QuantError::Validation(format!(
            "ONNX output contract mismatch: expected {EXPECTED_OUTPUT_NAMES:?}, got {outputs:?}"
        )));
    }
    Ok(())
}

fn extract_output_col(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    expected_batch: usize,
) -> Result<Vec<f32>> {
    let value = outputs
        .get(name)
        .ok_or_else(|| QuantError::Validation(format!("missing ONNX output tensor '{name}'")))?;

    let (shape, data) = value.try_extract_tensor::<f32>().map_err(|e| {
        QuantError::Validation(format!("failed to extract float32 tensor '{name}': {e}"))
    })?;

    let dims: Vec<i64> = shape.iter().copied().collect();
    if dims != [expected_batch as i64, 1] {
        return Err(QuantError::Validation(format!(
            "ONNX output '{name}' expected shape [{expected_batch}, 1], got {dims:?}"
        )));
    }
    if data.len() != expected_batch {
        return Err(QuantError::Validation(format!(
            "ONNX output '{name}' expected {expected_batch} elements, got {}",
            data.len()
        )));
    }

    Ok(data.to_vec())
}
