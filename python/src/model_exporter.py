"""Champion model training, ONNX export, manifest.json generation, and ORT parity check.

Implements ADR-004, ADR-005, ADR-006, and DATA_CONTRACTS.md Section 3.
Generates `artifacts/models/v1.0/model.onnx` and `artifacts/models/v1.0/manifest.json`
matching `rust/crates/shared-types/src/manifest.rs` 1:1.

Unified ONNX interface regardless of Champion (NN-01 or BM-02):
- Input:
    * `features`: float32 tensor of shape `[batch, window_size, num_features]`
      (window_size=20 for NN-01; window_size=1 for BM-02)
- Outputs:
    * `dir_prob`: float32 tensor of shape `[batch, 1]` in [0, 1]
    * `ret_pred`: float32 tensor of shape `[batch, 1]`
    * `vol_pred`: float32 tensor of shape `[batch, 1]` strictly >= 1e-6
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, compose, helper
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler

from src.benchmark_suite import BenchmarkResult, safe_mcc
from src.data_loader import (
    FEATURE_COLUMNS_V1,
    WalkForwardConfig,
    build_sequences_3d,
    filter_labeled_rows,
    load_snapshot,
)
from src.nn_trainer import (
    MultiTaskGRUAttn,
    MultiTaskGRUInferenceWrapper,
    NNConfig,
    _build_indexed_causal_windows,
    resolve_device,
    train_model_with_early_stopping,
)

DRIFT_QUANTILE_LEVELS: Tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)
DRIFT_HIST_BINS: int = 10


@dataclass
class ParityReport:
    """Numerical parity verification between Python reference model and onnxruntime."""

    champion: str
    n_samples: int
    max_abs_diff_dir_prob: float
    max_abs_diff_ret_pred: float
    max_abs_diff_vol_pred: float
    tolerance: float
    passed: bool


def compute_drift_baseline(
    X_train_raw: np.ndarray,
    feature_order: Sequence[str] = FEATURE_COLUMNS_V1,
    n_bins: int = DRIFT_HIST_BINS,
) -> Dict[str, Dict[str, List[float]]]:
    """Compute per-feature quantiles and histogram distributions for KS/PSI in Rust."""
    quantiles_map: Dict[str, List[float]] = {}
    edges_map: Dict[str, List[float]] = {}
    probs_map: Dict[str, List[float]] = {}

    for col_idx, name in enumerate(feature_order):
        col = X_train_raw[:, col_idx].astype(np.float64)
        q_vals = np.quantile(col, DRIFT_QUANTILE_LEVELS).tolist()
        quantiles_map[name] = [float(v) for v in q_vals]

        c_min = float(np.min(col))
        c_max = float(np.max(col))
        if c_max - c_min < 1e-12:
            # Degenerate constant feature fallback with strictly increasing edges
            edges = np.linspace(c_min - 0.5, c_max + 0.5, n_bins + 1)
        else:
            edges = np.linspace(c_min, c_max, n_bins + 1)

        counts, bin_edges = np.histogram(col, bins=edges)
        # Smooth with tiny floor so PSI in Rust never divides by zero
        probs = (counts.astype(np.float64) + 1e-6)
        probs = probs / float(np.sum(probs))

        edges_map[name] = [float(v) for v in bin_edges.tolist()]
        probs_map[name] = [float(v) for v in probs.tolist()]

    return {
        "quantiles": quantiles_map,
        "histogram_edges": edges_map,
        "histogram_probs": probs_map,
    }


def build_manifest_dict(
    model_version: str,
    feature_set_version: str,
    window_size: int,
    feature_order: Sequence[str],
    scaler: RobustScaler,
    X_train_raw: np.ndarray,
    oos_result: BenchmarkResult,
    sharpe: float = 0.0,
    max_drawdown: float = 0.0,
) -> Dict[str, Any]:
    """Build manifest dict matching `rust/crates/shared-types/src/manifest.rs` 1:1."""
    center = [float(v) for v in scaler.center_.tolist()]
    scale = [float(v) for v in scaler.scale_.tolist()]
    if len(center) != len(feature_order) or len(scale) != len(feature_order):
        raise ValueError("Scaler dimensions do not match feature_order")
    if any((not np.isfinite(v)) or v <= 0.0 for v in scale):
        raise ValueError("Scaler scale contains non-finite or non-positive values")

    pinball_vol_q50 = 0.5 * float(oos_result.mae_vol_mean)

    return {
        "model_version": model_version,
        "feature_set_version": feature_set_version,
        "window_size": int(window_size),
        "feature_order": list(feature_order),
        "scaler": {
            "scaler_type": "RobustScaler",
            "center": center,
            "scale": scale,
        },
        "drift_baseline": compute_drift_baseline(X_train_raw, feature_order),
        "validation_metrics": {
            "mcc": float(oos_result.mcc_dir_mean),
            "mae": float(oos_result.mae_ret_mean),
            "pinball_or_huber": float(pinball_vol_q50),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_drawdown),
        },
    }


def export_nn_to_onnx(
    model: MultiTaskGRUAttn,
    window_size: int,
    num_features: int,
    output_path: Path,
) -> None:
    """Export PyTorch MultiTaskGRUAttn to ONNX with unified (dir_prob, ret_pred, vol_pred) outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    wrapper = MultiTaskGRUInferenceWrapper(cpu_model).eval()

    dummy_input = torch.zeros((1, window_size, num_features), dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "input_names": ["features"],
        "output_names": ["dir_prob", "ret_pred", "vol_pred"],
        "dynamic_axes": {
            "features": {0: "batch"},
            "dir_prob": {0: "batch"},
            "ret_pred": {0: "batch"},
            "vol_pred": {0: "batch"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    # Force legacy TorchScript exporter on PyTorch >=2.5 so dynamo/onnxscript is not required
    try:
        torch.onnx.export(wrapper, (dummy_input,), str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_input,), str(output_path), **export_kwargs)

    model_proto = onnx.load(str(output_path))
    onnx.checker.check_model(model_proto)


def _train_final_bm02(
    X_train: np.ndarray,
    y_train: Dict[str, np.ndarray],
    X_val: np.ndarray,
    y_val: Dict[str, np.ndarray],
) -> Tuple[
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingRegressor,
]:
    """Fit BM-02 triplet using the exact Val selection grid from `benchmark_suite.py`."""
    grid = (
        (3, 1.0),
        (5, 1.0),
        (3, 5.0),
    )

    best_clf = None
    best_mcc = -2.0
    for max_depth, l2_reg in grid:
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=max_depth,
            learning_rate=0.05,
            l2_regularization=l2_reg,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=42,
        )
        clf.fit(X_train, y_train["dir"])
        score = safe_mcc(y_val["dir"], clf.predict(X_val))
        if score > best_mcc:
            best_mcc = score
            best_clf = clf

    best_ret = None
    best_ret_mae = float("inf")
    for max_depth, l2_reg in grid:
        reg = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=200,
            max_depth=max_depth,
            learning_rate=0.05,
            l2_regularization=l2_reg,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X_train, y_train["ret"])
        mae = float(mean_absolute_error(y_val["ret"], reg.predict(X_val)))
        if mae < best_ret_mae:
            best_ret_mae = mae
            best_ret = reg

    best_vol = None
    best_vol_mae = float("inf")
    for max_depth, l2_reg in grid:
        reg = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=200,
            max_depth=max_depth,
            learning_rate=0.05,
            l2_regularization=l2_reg,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X_train, y_train["vol"])
        mae = float(mean_absolute_error(y_val["vol"], np.clip(reg.predict(X_val), 1e-6, None)))
        if mae < best_vol_mae:
            best_vol_mae = mae
            best_vol = reg

    assert best_clf is not None and best_ret is not None and best_vol is not None
    return best_clf, best_ret, best_vol


def export_bm02_to_onnx(
    clf: HistGradientBoostingClassifier,
    ret_reg: HistGradientBoostingRegressor,
    vol_reg: HistGradientBoostingRegressor,
    num_features: int,
    output_path: Path,
) -> None:
    """Export BM-02 (3 HGB models) as a single unified ONNX graph.

    Input:  `features` float32 [batch, 1, num_features]
    Outputs: `dir_prob`, `ret_pred`, `vol_pred` float32 [batch, 1]
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    output_path.parent.mkdir(parents=True, exist_ok=True)
    initial_type = [("x2d", FloatTensorType([None, num_features]))]

    m_dir = convert_sklearn(
        clf,
        initial_types=initial_type,
        options={id(clf): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    m_ret = convert_sklearn(
        ret_reg,
        initial_types=initial_type,
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    m_vol = convert_sklearn(
        vol_reg,
        initial_types=initial_type,
        target_opset={"": 17, "ai.onnx.ml": 3},
    )

    m_dir_p = compose.add_prefix(m_dir, prefix="dir_")
    m_ret_p = compose.add_prefix(m_ret, prefix="ret_")
    m_vol_p = compose.add_prefix(m_vol, prefix="vol_")

    # Shared input: `features` [batch, 1, F] -> Squeeze(axis=1) -> `shared_x2d` [batch, F]
    squeeze_axes = helper.make_tensor("squeeze_axes", TensorProto.INT64, [1], [1])
    squeeze_node = helper.make_node(
        "Squeeze",
        inputs=["features", "squeeze_axes"],
        outputs=["shared_x2d"],
        name="input_squeeze",
    )

    def _rewire_input(model_proto: onnx.ModelProto, old_in: str, new_in: str) -> None:
        for node in model_proto.graph.node:
            for i, inp in enumerate(node.input):
                if inp == old_in:
                    node.input[i] = new_in

    _rewire_input(m_dir_p, m_dir_p.graph.input[0].name, "shared_x2d")
    _rewire_input(m_ret_p, m_ret_p.graph.input[0].name, "shared_x2d")
    _rewire_input(m_vol_p, m_vol_p.graph.input[0].name, "shared_x2d")

    # Direction output: probabilities tensor is output[1] with shape [batch, 2] -> slice [:, 1:2]
    dir_probs_name = m_dir_p.graph.output[1].name
    slice_starts = helper.make_tensor("dir_slice_starts", TensorProto.INT64, [1], [1])
    slice_ends = helper.make_tensor("dir_slice_ends", TensorProto.INT64, [1], [2])
    slice_axes = helper.make_tensor("dir_slice_axes", TensorProto.INT64, [1], [1])
    dir_slice_node = helper.make_node(
        "Slice",
        inputs=[dir_probs_name, "dir_slice_starts", "dir_slice_ends", "dir_slice_axes"],
        outputs=["dir_prob"],
        name="extract_pos_prob",
    )

    # Return output: identity rename to `ret_pred` [batch, 1]
    ret_raw_name = m_ret_p.graph.output[0].name
    ret_id_node = helper.make_node(
        "Identity",
        inputs=[ret_raw_name],
        outputs=["ret_pred"],
        name="rename_ret_pred",
    )

    # Volatility output: clip >= 1e-6 -> `vol_pred` [batch, 1]
    vol_raw_name = m_vol_p.graph.output[0].name
    vol_min_tensor = helper.make_tensor("vol_min_eps", TensorProto.FLOAT, [], [1e-6])
    vol_clip_node = helper.make_node(
        "Clip",
        inputs=[vol_raw_name, "vol_min_eps"],
        outputs=["vol_pred"],
        name="clip_vol_pred",
    )

    all_nodes = (
        [squeeze_node]
        + list(m_dir_p.graph.node)
        + list(m_ret_p.graph.node)
        + list(m_vol_p.graph.node)
        + [dir_slice_node, ret_id_node, vol_clip_node]
    )
    all_inits = (
        [squeeze_axes, slice_starts, slice_ends, slice_axes, vol_min_tensor]
        + list(m_dir_p.graph.initializer)
        + list(m_ret_p.graph.initializer)
        + list(m_vol_p.graph.initializer)
    )

    graph = helper.make_graph(
        nodes=all_nodes,
        name="nvda_bm02_multitask",
        inputs=[
            helper.make_tensor_value_info(
                "features", TensorProto.FLOAT, ["batch", 1, num_features]
            )
        ],
        outputs=[
            helper.make_tensor_value_info("dir_prob", TensorProto.FLOAT, ["batch", 1]),
            helper.make_tensor_value_info("ret_pred", TensorProto.FLOAT, ["batch", 1]),
            helper.make_tensor_value_info("vol_pred", TensorProto.FLOAT, ["batch", 1]),
        ],
        initializer=all_inits,
    )

    opset_map: Dict[str, int] = {}
    for m in (m_dir_p, m_ret_p, m_vol_p):
        for imp in m.opset_import:
            opset_map[imp.domain] = max(opset_map.get(imp.domain, 0), int(imp.version))
    opset_imports = [helper.make_opsetid(dom, ver) for dom, ver in opset_map.items()]

    combined = helper.make_model(graph, opset_imports=opset_imports, producer_name="nvda-quant-train")
    combined.ir_version = max(m_dir_p.ir_version, m_ret_p.ir_version, m_vol_p.ir_version)
    onnx.checker.check_model(combined)
    onnx.save(combined, str(output_path))


def verify_onnx_parity(
    onnx_path: Path,
    X_sample_3d: np.ndarray,
    ref_dir_prob: np.ndarray,
    ref_ret_pred: np.ndarray,
    ref_vol_pred: np.ndarray,
    champion: str,
    tolerance: float = 1e-4,
) -> ParityReport:
    """Verify ONNX model outputs against Python reference predictions via onnxruntime."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    input_names = [inp.name for inp in sess.get_inputs()]
    output_names = [out.name for out in sess.get_outputs()]
    if input_names != ["features"]:
        raise ValueError(f"Expected ONNX input ['features'], got {input_names}")
    if output_names != ["dir_prob", "ret_pred", "vol_pred"]:
        raise ValueError(
            f"Expected ONNX outputs ['dir_prob', 'ret_pred', 'vol_pred'], got {output_names}"
        )

    X_f32 = np.ascontiguousarray(X_sample_3d, dtype=np.float32)
    ort_dir, ort_ret, ort_vol = sess.run(output_names, {"features": X_f32})

    for name, arr in (("dir_prob", ort_dir), ("ret_pred", ort_ret), ("vol_pred", ort_vol)):
        if arr.shape != (len(X_f32), 1):
            raise ValueError(f"ONNX output '{name}' expected shape {(len(X_f32), 1)}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"ONNX output '{name}' contains non-finite values")

    if np.min(ort_dir) < -1e-6 or np.max(ort_dir) > 1.0 + 1e-6:
        raise ValueError(f"ONNX dir_prob out of [0, 1] bounds: [{np.min(ort_dir)}, {np.max(ort_dir)}]")
    if np.min(ort_vol) < 1e-6 - 1e-9:
        raise ValueError(f"ONNX vol_pred below 1e-6 floor: {np.min(ort_vol)}")

    diff_dir = float(np.max(np.abs(ort_dir.reshape(-1) - ref_dir_prob.reshape(-1))))
    diff_ret = float(np.max(np.abs(ort_ret.reshape(-1) - ref_ret_pred.reshape(-1))))
    diff_vol = float(np.max(np.abs(ort_vol.reshape(-1) - ref_vol_pred.reshape(-1))))

    passed = max(diff_dir, diff_ret, diff_vol) <= tolerance
    report = ParityReport(
        champion=champion,
        n_samples=int(len(X_f32)),
        max_abs_diff_dir_prob=diff_dir,
        max_abs_diff_ret_pred=diff_ret,
        max_abs_diff_vol_pred=diff_vol,
        tolerance=tolerance,
        passed=passed,
    )
    if not passed:
        raise AssertionError(
            f"ONNX parity failed for {champion} (tol={tolerance}): "
            f"dir={diff_dir:.3e}, ret={diff_ret:.3e}, vol={diff_vol:.3e}"
        )
    return report


def export_champion_artifacts(
    snapshot_path: str | Path,
    champion: str,
    oos_result: BenchmarkResult,
    output_dir: str | Path,
    model_version: str = "v1.0.0",
    nn_config: NNConfig | None = None,
    wf_config: WalkForwardConfig | None = None,
    device_name: str | None = None,
) -> Tuple[Path, Path, ParityReport]:
    """Train final Champion on full labeled history (with 5-day purge before final Val),
    export `model.onnx` + `manifest.json`, and verify strict ONNX Runtime parity.
    """
    if champion not in ("NN-01", "BM-02"):
        raise ValueError(f"Unsupported champion '{champion}'; expected 'NN-01' or 'BM-02'")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"

    wf = wf_config or WalkForwardConfig()
    df = load_snapshot(snapshot_path)
    labeled = filter_labeled_rows(df)
    feature_set_version = str(labeled["feature_set_version"].iloc[-1])

    X_all_raw = labeled.loc[:, list(FEATURE_COLUMNS_V1)].to_numpy(dtype=np.float64)
    y_all = {
        "dir": labeled["target_dir_5d"].to_numpy(dtype=np.int64),
        "ret": labeled["target_ret_5d"].to_numpy(dtype=np.float64),
        "vol": labeled["target_vol_5d"].to_numpy(dtype=np.float64),
    }

    n = len(labeled)
    val_start = n - wf.val_size
    train_end = val_start - wf.purge_gap
    if train_end <= 60:
        raise ValueError(f"Insufficient labeled history ({n}) for final purged Train/Val split")

    train_idx = np.arange(0, train_end, dtype=np.int64)
    val_idx = np.arange(val_start, n, dtype=np.int64)

    X_train_raw = X_all_raw[train_idx]
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_all_scaled = scaler.transform(X_all_raw)
    X_val_scaled = X_all_scaled[val_idx]

    y_train = {k: v[train_idx] for k, v in y_all.items()}
    y_val = {k: v[val_idx] for k, v in y_all.items()}

    num_features = len(FEATURE_COLUMNS_V1)

    if champion == "NN-01":
        cfg = nn_config or NNConfig()
        device = resolve_device(device_name)
        X_tr_3d_f64, y_tr_3d = build_sequences_3d(X_train_scaled, cfg.window_size, y_train)
        assert y_tr_3d is not None
        X_tr_3d = X_tr_3d_f64.astype(np.float32)
        X_va_3d = _build_indexed_causal_windows(
            X_all_scaled.astype(np.float32), val_idx, cfg.window_size
        )

        model, _ = train_model_with_early_stopping(
            X_tr_3d, y_tr_3d, X_va_3d, y_val, cfg, device=device, fold_seed=cfg.seed
        )
        export_nn_to_onnx(model, cfg.window_size, num_features, onnx_path)

        model_cpu = model.to("cpu").eval()
        with torch.no_grad():
            d_log, r_p, v_p = model_cpu(torch.from_numpy(X_va_3d))
            ref_dir = torch.sigmoid(d_log).numpy().astype(np.float32)
            ref_ret = r_p.numpy().astype(np.float32)
            ref_vol = v_p.numpy().astype(np.float32)

        parity = verify_onnx_parity(
            onnx_path,
            X_va_3d,
            ref_dir,
            ref_ret,
            ref_vol,
            champion=champion,
            tolerance=1e-5,
        )
        window_size = cfg.window_size
    else:
        clf, ret_reg, vol_reg = _train_final_bm02(X_train_scaled, y_train, X_val_scaled, y_val)
        export_bm02_to_onnx(clf, ret_reg, vol_reg, num_features, onnx_path)

        # Evaluate sklearn reference on the exact float32 tensor passed to ONNX Runtime
        X_va_f32_2d = np.ascontiguousarray(X_val_scaled, dtype=np.float32)
        X_va_f32_3d = X_va_f32_2d[:, np.newaxis, :]
        ref_dir = clf.predict_proba(X_va_f32_2d)[:, 1:2].astype(np.float32)
        ref_ret = ret_reg.predict(X_va_f32_2d).reshape(-1, 1).astype(np.float32)
        ref_vol = np.clip(vol_reg.predict(X_va_f32_2d), 1e-6, None).reshape(-1, 1).astype(np.float32)

        parity = verify_onnx_parity(
            onnx_path,
            X_va_f32_3d,
            ref_dir,
            ref_ret,
            ref_vol,
            champion=champion,
            tolerance=1e-4,
        )
        window_size = 1

    manifest = build_manifest_dict(
        model_version=model_version,
        feature_set_version=feature_set_version,
        window_size=window_size,
        feature_order=FEATURE_COLUMNS_V1,
        scaler=scaler,
        X_train_raw=X_train_raw,
        oos_result=oos_result,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return onnx_path, manifest_path, parity


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Champion model (NN-01 or BM-02) to ONNX + manifest.json."
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--eval-json",
        type=Path,
        required=True,
        help="Evaluation JSON produced by `python -m src.nn_trainer --output-json ...`",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models/v1.0"),
    )
    parser.add_argument("--model-version", type=str, default="v1.0.0")
    parser.add_argument("--force-champion", choices=("NN-01", "BM-02"), default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    eval_payload = json.loads(args.eval_json.read_text(encoding="utf-8"))
    champion = args.force_champion or eval_payload["comparison"]["champion"]

    if champion == "NN-01":
        res_dict = eval_payload["nn_result"]
        nn_cfg = NNConfig(**eval_payload["nn_config"])
    else:
        res_dict = next(b for b in eval_payload["benchmarks"] if b["run_id"] == "BM-02")
        nn_cfg = None

    oos_result = BenchmarkResult(
        run_id=res_dict["run_id"],
        model_name=res_dict["model_name"],
        n_folds=res_dict["n_folds"],
        mcc_dir_mean=res_dict["mcc_dir_mean"],
        mcc_dir_std=res_dict["mcc_dir_std"],
        mae_ret_mean=res_dict["mae_ret_mean"],
        mae_ret_std=res_dict["mae_ret_std"],
        spearman_ic_mean=res_dict["spearman_ic_mean"],
        spearman_ic_std=res_dict["spearman_ic_std"],
        mae_vol_mean=res_dict["mae_vol_mean"],
        mae_vol_std=res_dict["mae_vol_std"],
        folds=[],
    )

    onnx_path, manifest_path, parity = export_champion_artifacts(
        snapshot_path=args.snapshot,
        champion=champion,
        oos_result=oos_result,
        output_dir=args.output_dir,
        model_version=args.model_version,
        nn_config=nn_cfg,
        device_name=args.device,
    )

    print(f"Champion exported: {champion}")
    print(f"ONNX artifact:     {onnx_path}")
    print(f"Manifest:          {manifest_path}")
    print(
        f"ORT Parity PASS ({parity.n_samples} samples, tol={parity.tolerance:.1e}): "
        f"max_abs_diff dir={parity.max_abs_diff_dir_prob:.3e}, "
        f"ret={parity.max_abs_diff_ret_pred:.3e}, "
        f"vol={parity.max_abs_diff_vol_pred:.3e}"
    )


if __name__ == "__main__":
    main()
