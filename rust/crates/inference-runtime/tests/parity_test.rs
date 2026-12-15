use std::fs;
use std::path::PathBuf;

use inference_runtime::{
    BreakerReason, CircuitBreakerStatus, InferenceEngine, NonFiniteKind,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ParityReference {
    model_version: String,
    feature_set_version: String,
    window_size: usize,
    feature_order: Vec<String>,
    n_samples: usize,
    samples: Vec<ParitySample>,
}

#[derive(Debug, Deserialize)]
struct ParitySample {
    #[allow(dead_code)]
    timestamp: String,
    raw_features: Vec<f64>,
    scaled_features_f32: Vec<f32>,
    dir_prob: f32,
    ret_pred: f32,
    vol_pred: f32,
}

fn model_v1_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/models/v1.0")
}

fn load_parity_reference() -> ParityReference {
    let ref_path = model_v1_dir().join("parity_reference.json");
    let raw = fs::read_to_string(&ref_path).unwrap_or_else(|e| {
        panic!(
            "failed to read parity reference '{}': {e}",
            ref_path.display()
        )
    });
    serde_json::from_str(&raw).expect("valid parity_reference.json")
}

#[test]
fn gate3_rust_vs_python_onnxruntime_parity() {
    let reference = load_parity_reference();
    assert_eq!(reference.n_samples, reference.samples.len());
    assert!(reference.n_samples >= 100);

    let mut engine =
        InferenceEngine::from_dir(model_v1_dir()).expect("load v1.0 model.onnx + manifest.json");
    assert_eq!(engine.manifest().model_version, reference.model_version);
    assert_eq!(
        engine.manifest().feature_set_version,
        reference.feature_set_version
    );
    assert_eq!(engine.manifest().window_size, reference.window_size);
    assert_eq!(engine.manifest().feature_order, reference.feature_order);

    // 1. Verify exact RobustScaler parity against Python/scikit-learn float32 scaled inputs.
    let mut max_scaler_diff = 0.0_f64;
    for sample in &reference.samples {
        let rust_scaled = engine
            .scaler()
            .transform_window_to_f32(
                &reference.feature_order,
                std::slice::from_ref(&sample.raw_features),
            )
            .expect("Rust RobustScaler succeeds");
        assert_eq!(rust_scaled.len(), sample.scaled_features_f32.len());
        for (&r, &p) in rust_scaled.iter().zip(sample.scaled_features_f32.iter()) {
            let diff = (f64::from(r) - f64::from(p)).abs();
            if diff > max_scaler_diff {
                max_scaler_diff = diff;
            }
        }
    }
    assert!(
        max_scaler_diff <= 1e-6,
        "RobustScaler parity exceeded 1e-6: max_abs_diff={max_scaler_diff:.3e}"
    );

    // 2. Verify batched ONNX inference parity across all 126 real validation samples.
    let batch: Vec<Vec<Vec<f64>>> = reference
        .samples
        .iter()
        .map(|s| vec![s.raw_features.clone()])
        .collect();
    let preds = engine
        .predict_batch(&reference.feature_order, &batch)
        .expect("batched ONNX inference succeeds");
    assert_eq!(preds.len(), reference.n_samples);

    let mut max_diff_dir = 0.0_f64;
    let mut max_diff_ret = 0.0_f64;
    let mut max_diff_vol = 0.0_f64;

    for (pred, sample) in preds.iter().zip(reference.samples.iter()) {
        let verdict = engine.circuit_breaker().check_prediction(*pred);
        assert_eq!(
            verdict.status,
            CircuitBreakerStatus::Healthy,
            "unexpected breaker verdict on real validation sample: {:?}",
            verdict.reasons
        );

        max_diff_dir = max_diff_dir.max((f64::from(pred.dir_prob) - f64::from(sample.dir_prob)).abs());
        max_diff_ret = max_diff_ret.max((f64::from(pred.ret_pred) - f64::from(sample.ret_pred)).abs());
        max_diff_vol = max_diff_vol.max((f64::from(pred.vol_pred) - f64::from(sample.vol_pred)).abs());
    }

    // 3. Verify single-row inference matches batched inference identically.
    let single = engine
        .predict_row(&reference.feature_order, &reference.samples[0].raw_features)
        .expect("single-row inference succeeds");
    assert!((single.dir_prob - preds[0].dir_prob).abs() <= 1e-7);
    assert!((single.ret_pred - preds[0].ret_pred).abs() <= 1e-7);
    assert!((single.vol_pred - preds[0].vol_pred).abs() <= 1e-7);

    println!(
        "GATE3_PARITY n_samples={} scaler_max_abs_diff={:.3e} dir_prob_max_abs_diff={:.3e} ret_pred_max_abs_diff={:.3e} vol_pred_max_abs_diff={:.3e}",
        reference.n_samples, max_scaler_diff, max_diff_dir, max_diff_ret, max_diff_vol
    );

    const PARITY_TOL: f64 = 1e-4;
    assert!(
        max_diff_dir <= PARITY_TOL,
        "dir_prob parity failed: {max_diff_dir:.3e} > {PARITY_TOL:.1e}"
    );
    assert!(
        max_diff_ret <= PARITY_TOL,
        "ret_pred parity failed: {max_diff_ret:.3e} > {PARITY_TOL:.1e}"
    );
    assert!(
        max_diff_vol <= PARITY_TOL,
        "vol_pred parity failed: {max_diff_vol:.3e} > {PARITY_TOL:.1e}"
    );
}

#[test]
fn drift_detector_evaluates_real_validation_and_trips_on_severe_shift() {
    let reference = load_parity_reference();
    let engine = InferenceEngine::from_dir(model_v1_dir()).expect("load v1.0 artifacts");

    let real_rows: Vec<Vec<f64>> = reference
        .samples
        .iter()
        .map(|s| s.raw_features.clone())
        .collect();
    let report = engine
        .drift_detector()
        .evaluate_batch(&reference.feature_order, &real_rows)
        .expect("drift evaluation on real validation rows");

    assert_eq!(report.features.len(), reference.feature_order.len());
    assert_eq!(report.sample_size, reference.n_samples);
    assert!(report.max_psi.is_finite());
    assert!(report.max_ks.is_finite());

    // Inject severe regime shift on nvda_log_ret_1d (col 0) and vix_level (col 24).
    let mut shifted_rows = real_rows.clone();
    for row in &mut shifted_rows {
        row[0] = 0.85;
        row[24] = 95.0;
    }

    let shifted_report = engine
        .drift_detector()
        .evaluate_batch(&reference.feature_order, &shifted_rows)
        .expect("drift evaluation on shifted rows");
    let verdict = engine.circuit_breaker().check_drift(&shifted_report);
    assert_eq!(verdict.status, CircuitBreakerStatus::Tripped);
    assert!(!verdict.allows_execution());
    assert!(verdict.reasons.iter().any(|r| matches!(
        r,
        BreakerReason::PsiThresholdExceeded { feature_name, severe: true, .. }
            if feature_name == "nvda_log_ret_1d" || feature_name == "vix_level"
    )));
    assert!(verdict.reasons.iter().any(|r| matches!(
        r,
        BreakerReason::KsThresholdExceeded { feature_name, severe: true, .. }
            if feature_name == "nvda_log_ret_1d" || feature_name == "vix_level"
    )));
}

#[test]
fn guarded_inference_blocks_corrupted_inputs_and_severe_drift_without_panic() {
    let reference = load_parity_reference();
    let mut engine = InferenceEngine::from_dir(model_v1_dir()).expect("load v1.0 artifacts");

    // Case 1: Clean single sample without drift batch -> Healthy + Some(prediction)
    let clean_window = vec![reference.samples[0].raw_features.clone()];
    let clean_out = engine.predict_window_guarded(&reference.feature_order, &clean_window, None);
    assert_eq!(clean_out.verdict.status, CircuitBreakerStatus::Healthy);
    assert!(clean_out.prediction.is_some());

    // Case 2: NaN and +Inf in input row -> Tripped + None, zero panics
    let mut bad_row = reference.samples[0].raw_features.clone();
    bad_row[0] = f64::NAN;
    bad_row[5] = f64::INFINITY;
    let bad_out = engine.predict_window_guarded(&reference.feature_order, &[bad_row], None);
    assert_eq!(bad_out.verdict.status, CircuitBreakerStatus::Tripped);
    assert!(bad_out.prediction.is_none());
    assert!(bad_out.raw_prediction.is_none());
    assert!(bad_out.verdict.reasons.contains(&BreakerReason::NonFiniteInput {
        step_index: 0,
        feature_name: "nvda_log_ret_1d".to_string(),
        value_kind: NonFiniteKind::NaN,
    }));
    assert!(bad_out.verdict.reasons.contains(&BreakerReason::NonFiniteInput {
        step_index: 0,
        feature_name: "nvda_realized_vol_5d".to_string(),
        value_kind: NonFiniteKind::PosInf,
    }));

    // Case 3: Swapped feature_order and wrong window_size -> Tripped + None, zero panics
    let mut swapped_names = reference.feature_order.clone();
    swapped_names.swap(0, 1);
    let wrong_window = vec![
        reference.samples[0].raw_features.clone(),
        reference.samples[1].raw_features.clone(),
    ];
    let schema_out = engine.predict_window_guarded(&swapped_names, &wrong_window, None);
    assert_eq!(schema_out.verdict.status, CircuitBreakerStatus::Tripped);
    assert!(schema_out.prediction.is_none());
    assert!(schema_out
        .verdict
        .reasons
        .iter()
        .any(|r| matches!(r, BreakerReason::FeatureSchemaMismatch { .. })));
    assert!(schema_out
        .verdict
        .reasons
        .iter()
        .any(|r| matches!(r, BreakerReason::WindowSizeMismatch { expected: 1, actual: 2 })));

    // Case 4: Valid inference row + severely drifted drift-monitoring batch -> Tripped, blocks execution
    let mut drifted_batch: Vec<Vec<f64>> = reference
        .samples
        .iter()
        .map(|s| s.raw_features.clone())
        .collect();
    for row in &mut drifted_batch {
        row[0] = 0.90;
        row[24] = 90.0;
    }
    let drift_out = engine.predict_window_guarded(
        &reference.feature_order,
        &clean_window,
        Some(&drifted_batch),
    );
    assert_eq!(drift_out.verdict.status, CircuitBreakerStatus::Tripped);
    assert!(drift_out.prediction.is_none());
    assert!(drift_out.raw_prediction.is_some());
    assert!(drift_out.drift_report.is_some());

    // Audit serialization check
    let audit_json = serde_json::to_string(&drift_out).expect("GuardedPrediction serializes");
    assert!(audit_json.contains("psi_threshold_exceeded"));
}
