"""Unit tests for NN-01 trainer, causal 3D windowing, ONNX export & ORT parity, and manifest contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler

from src.benchmark_suite import BenchmarkResult, FoldMetrics
from src.data_loader import (
    FEATURE_COLUMNS_V1,
    WalkForwardConfig,
    generate_walk_forward_folds,
)
from src.model_exporter import (
    build_manifest_dict,
    export_bm02_to_onnx,
    export_nn_to_onnx,
    verify_onnx_parity,
)
from src.nn_trainer import (
    MultiTaskGRUAttn,
    MultiTaskUncertaintyLoss,
    build_causal_fold_sequences,
    compare_nn_vs_benchmarks,
    set_deterministic_seed,
)


def _make_synthetic_snapshot_df(n_rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2020-01-02", periods=n_rows, tz="UTC")
    data = {
        "timestamp": dates,
        "feature_set_version": ["v1.0"] * n_rows,
        "is_valid_row": [True] * n_rows,
    }
    for col in FEATURE_COLUMNS_V1:
        data[col] = rng.normal(loc=0.0, scale=1.0, size=n_rows)
    data["nvda_realized_vol_5d"] = np.abs(rng.normal(0.02, 0.005, size=n_rows)) + 0.005
    data["target_dir_5d"] = rng.integers(0, 2, size=n_rows).astype(np.float64)
    data["target_ret_5d"] = rng.normal(0.005, 0.05, size=n_rows)
    data["target_vol_5d"] = np.abs(rng.normal(0.025, 0.008, size=n_rows)) + 0.003
    return pd.DataFrame(data)


def test_causal_fold_sequences_zero_leakage() -> None:
    df = _make_synthetic_snapshot_df(n_rows=180)
    wf_cfg = WalkForwardConfig(
        train_size=80,
        val_size=30,
        test_size=20,
        step_size=20,
        purge_gap=5,
        expanding=True,
    )
    folds = generate_walk_forward_folds(df, config=wf_cfg)
    X_all_raw = df.loc[:, list(FEATURE_COLUMNS_V1)].to_numpy(dtype=np.float64)
    fold = folds[0]
    w = 20

    X_tr, y_tr, X_va, y_va, X_te, y_te = build_causal_fold_sequences(X_all_raw, fold, window_size=w)

    # Train stays strictly inside train_idx
    assert X_tr.shape == (len(fold.train_idx) - w + 1, w, len(FEATURE_COLUMNS_V1))
    assert len(y_tr["dir"]) == X_tr.shape[0]
    np.testing.assert_allclose(X_tr[0, -1], fold.X_train[w - 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(X_tr[-1, -1], fold.X_train[-1], rtol=1e-5, atol=1e-6)

    # Val preserves all 30 dates and aligns last step with fold.X_val (scaled by Train scaler)
    assert X_va.shape == (len(fold.val_idx), w, len(FEATURE_COLUMNS_V1))
    assert len(y_va["dir"]) == len(fold.val_idx)
    np.testing.assert_allclose(X_va[:, -1, :], fold.X_val, rtol=1e-5, atol=1e-5)

    # Test preserves all 20 dates and aligns last step with fold.X_test
    assert X_te.shape == (len(fold.test_idx), w, len(FEATURE_COLUMNS_V1))
    assert len(y_te["dir"]) == len(fold.test_idx)
    np.testing.assert_allclose(X_te[:, -1, :], fold.X_test, rtol=1e-5, atol=1e-5)


def test_multitask_gru_attn_shapes_and_gradients() -> None:
    set_deterministic_seed(7)
    num_features = len(FEATURE_COLUMNS_V1)
    model = MultiTaskGRUAttn(num_features=num_features, hidden_dim=32, num_layers=2, dropout=0.1)
    criterion = MultiTaskUncertaintyLoss(huber_delta=0.05, pinball_quantile=0.5)

    x = torch.randn(8, 20, num_features, dtype=torch.float32)
    y_dir = torch.randint(0, 2, (8, 1)).float()
    y_ret = torch.randn(8, 1) * 0.05
    y_vol = torch.abs(torch.randn(8, 1)) * 0.02 + 0.005

    dir_logit, ret_pred, vol_pred = model(x)
    assert dir_logit.shape == (8, 1)
    assert ret_pred.shape == (8, 1)
    assert vol_pred.shape == (8, 1)
    assert torch.all(vol_pred >= 1e-6)

    loss, parts = criterion(dir_logit, ret_pred, vol_pred, y_dir, y_ret, y_vol)
    assert torch.isfinite(loss)
    assert all(np.isfinite(p) for p in parts)

    loss.backward()
    assert criterion.log_vars.grad is not None
    assert torch.isfinite(criterion.log_vars.grad).all()


def test_nn_onnx_export_and_ort_parity(tmp_path: Path) -> None:
    set_deterministic_seed(11)
    num_features = len(FEATURE_COLUMNS_V1)
    window_size = 20
    model = MultiTaskGRUAttn(num_features=num_features, hidden_dim=32, num_layers=2, dropout=0.1)
    model.eval()

    onnx_path = tmp_path / "nn_model.onnx"
    export_nn_to_onnx(model, window_size=window_size, num_features=num_features, output_path=onnx_path)

    for batch_size in (1, 8):
        x_np = np.random.default_rng(batch_size).normal(
            size=(batch_size, window_size, num_features)
        ).astype(np.float32)
        with torch.no_grad():
            d_log, r_p, v_p = model(torch.from_numpy(x_np))
            ref_dir = torch.sigmoid(d_log).numpy()
            ref_ret = r_p.numpy()
            ref_vol = v_p.numpy()

        report = verify_onnx_parity(
            onnx_path,
            x_np,
            ref_dir,
            ref_ret,
            ref_vol,
            champion="NN-01",
            tolerance=1e-5,
        )
        assert report.passed
        assert report.n_samples == batch_size


def test_bm02_onnx_export_and_ort_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    num_features = len(FEATURE_COLUMNS_V1)
    X_train = rng.normal(size=(200, num_features)).astype(np.float64)
    y_dir = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0.0).astype(np.int64)
    y_ret = 0.02 * X_train[:, 0] - 0.01 * X_train[:, 2] + rng.normal(0, 0.01, size=200)
    y_vol = np.clip(0.02 + 0.005 * np.abs(X_train[:, 3]), 1e-4, None)

    clf = HistGradientBoostingClassifier(max_iter=30, max_depth=3, random_state=42).fit(X_train, y_dir)
    ret_reg = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=30, max_depth=3, random_state=42
    ).fit(X_train, y_ret)
    vol_reg = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=30, max_depth=3, random_state=42
    ).fit(X_train, y_vol)

    onnx_path = tmp_path / "bm02_model.onnx"
    export_bm02_to_onnx(clf, ret_reg, vol_reg, num_features=num_features, output_path=onnx_path)

    for batch_size in (1, 16):
        X_test_2d = rng.normal(size=(batch_size, num_features)).astype(np.float32)
        X_test_3d = X_test_2d[:, np.newaxis, :]
        ref_dir = clf.predict_proba(X_test_2d)[:, 1:2].astype(np.float32)
        ref_ret = ret_reg.predict(X_test_2d).reshape(-1, 1).astype(np.float32)
        ref_vol = np.clip(vol_reg.predict(X_test_2d), 1e-6, None).reshape(-1, 1).astype(np.float32)

        report = verify_onnx_parity(
            onnx_path,
            X_test_3d,
            ref_dir,
            ref_ret,
            ref_vol,
            champion="BM-02",
            tolerance=1e-4,
        )
        assert report.passed
        assert report.n_samples == batch_size

    # Verify ONNX input/output metadata names explicitly
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["features"]
    assert [o.name for o in sess.get_outputs()] == ["dir_prob", "ret_pred", "vol_pred"]


def test_manifest_matches_rust_contract() -> None:
    rng = np.random.default_rng(99)
    X_raw = rng.normal(size=(150, len(FEATURE_COLUMNS_V1)))
    scaler = RobustScaler().fit(X_raw)
    oos = BenchmarkResult(
        run_id="BM-02",
        model_name="HistGradientBoosting",
        n_folds=32,
        mcc_dir_mean=0.0747,
        mcc_dir_std=0.1421,
        mae_ret_mean=0.06207,
        mae_ret_std=0.03146,
        spearman_ic_mean=0.1228,
        spearman_ic_std=0.1800,
        mae_vol_mean=0.01151,
        mae_vol_std=0.00541,
        folds=[],
    )
    manifest = build_manifest_dict(
        model_version="v1.0.0",
        feature_set_version="v1.0",
        window_size=1,
        feature_order=FEATURE_COLUMNS_V1,
        scaler=scaler,
        X_train_raw=X_raw,
        oos_result=oos,
    )

    # Exact top-level keys matching `rust/crates/shared-types/src/manifest.rs`
    assert set(manifest.keys()) == {
        "model_version",
        "feature_set_version",
        "window_size",
        "feature_order",
        "scaler",
        "drift_baseline",
        "validation_metrics",
    }
    assert set(manifest["scaler"].keys()) == {"scaler_type", "center", "scale"}
    assert set(manifest["drift_baseline"].keys()) == {
        "quantiles",
        "histogram_edges",
        "histogram_probs",
    }
    assert set(manifest["validation_metrics"].keys()) == {
        "mcc",
        "mae",
        "pinball_or_huber",
        "sharpe",
        "max_drawdown",
    }

    assert manifest["scaler"]["scaler_type"] == "RobustScaler"
    assert len(manifest["scaler"]["center"]) == len(FEATURE_COLUMNS_V1)
    assert len(manifest["scaler"]["scale"]) == len(FEATURE_COLUMNS_V1)
    assert all(s > 0.0 and np.isfinite(s) for s in manifest["scaler"]["scale"])

    for col in FEATURE_COLUMNS_V1:
        probs = manifest["drift_baseline"]["histogram_probs"][col]
        edges = manifest["drift_baseline"]["histogram_edges"][col]
        assert len(edges) == len(probs) + 1
        assert np.isclose(sum(probs), 1.0, atol=1e-9)
        assert all(p > 0.0 for p in probs)


def test_compare_nn_vs_benchmarks_promotion_gates() -> None:
    def _mk_res(run_id: str, mcc: float, mae_ret: float, ic: float, mae_vol: float) -> BenchmarkResult:
        folds = [
            FoldMetrics(i, f"2020-01-{i+1:02d}", f"2020-03-{i+1:02d}", mcc, mae_ret, ic, mae_vol)
            for i in range(10)
        ]
        return BenchmarkResult(run_id, run_id, 10, mcc, 0.01, mae_ret, 0.005, ic, 0.02, mae_vol, 0.001, folds)

    bm00 = _mk_res("BM-00", 0.0, 0.052, 0.0, 0.0135)
    bm02 = _mk_res("BM-02", 0.075, 0.062, 0.12, 0.0115)

    nn_strong = _mk_res("NN-01", 0.12, 0.055, 0.15, 0.0110)
    comp_strong = compare_nn_vs_benchmarks(nn_strong, bm02, bm00)
    assert comp_strong["champion"] == "NN-01"
    assert comp_strong["composite_win_rate"] == pytest.approx(1.0)

    nn_weak = _mk_res("NN-01", 0.04, 0.064, 0.04, 0.0125)
    comp_weak = compare_nn_vs_benchmarks(nn_weak, bm02, bm00)
    assert comp_weak["champion"] == "BM-02"


def test_exported_v1_artifacts_if_present() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = repo_root / "artifacts" / "models" / "v1.0"
    onnx_path = model_dir / "model.onnx"
    manifest_path = model_dir / "manifest.json"
    if not onnx_path.exists() or not manifest_path.exists():
        pytest.skip("v1.0 exported artifacts not present")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_version"] == "v1.0.0"
    assert manifest["feature_set_version"] == "v1.0"
    assert manifest["feature_order"] == list(FEATURE_COLUMNS_V1)
    assert manifest["scaler"]["scaler_type"] == "RobustScaler"
    assert len(manifest["scaler"]["center"]) == len(FEATURE_COLUMNS_V1)
    assert len(manifest["scaler"]["scale"]) == len(FEATURE_COLUMNS_V1)
    assert set(manifest["validation_metrics"].keys()) == {
        "mcc",
        "mae",
        "pinball_or_huber",
        "sharpe",
        "max_drawdown",
    }
    assert all(np.isfinite(v) for v in manifest["validation_metrics"].values())

    w = int(manifest["window_size"])
    f = len(manifest["feature_order"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["features"]
    assert [o.name for o in sess.get_outputs()] == ["dir_prob", "ret_pred", "vol_pred"]

    for batch in (1, 5):
        x = np.zeros((batch, w, f), dtype=np.float32)
        dir_prob, ret_pred, vol_pred = sess.run(["dir_prob", "ret_pred", "vol_pred"], {"features": x})
        assert dir_prob.shape == (batch, 1)
        assert ret_pred.shape == (batch, 1)
        assert vol_pred.shape == (batch, 1)
        assert np.all(np.isfinite(dir_prob)) and np.all((dir_prob >= 0.0) & (dir_prob <= 1.0))
        assert np.all(np.isfinite(ret_pred))
        assert np.all(np.isfinite(vol_pred)) and np.all(vol_pred >= 1e-6)

