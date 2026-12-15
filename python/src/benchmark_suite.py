"""Walk-Forward Benchmark Suite (BM-00, BM-01, BM-02) for NVDA Quant Engine.

Implements ADR-005 & ADR-006:
- BM-00 (Level 0 — Naïve / Buy & Hold):
    * Direction: constant Buy & Hold (+1) -> MCC floor = 0.0
    * Return: constant Train mean return (Buy & Hold drift)
    * Volatility: past 5-day realized volatility persistence (`nvda_realized_vol_5d`)
- BM-01 (Level 1 — Linear):
    * Direction: LogisticRegression (C selected on Val)
    * Return: HuberRegressor (alpha selected on Val)
    * Volatility: HuberRegressor (alpha selected on Val, clipped >= 1e-6)
- BM-02 (Level 2 — HistGradientBoosting):
    * Direction: HistGradientBoostingClassifier (selected on Val)
    * Return: HistGradientBoostingRegressor (selected on Val)
    * Volatility: HistGradientBoostingRegressor (selected on Val, clipped >= 1e-6)

Evaluates all 3 tasks out-of-sample across all Walk-Forward folds with 5-day purge:
- Direction: MCC (Matthews Correlation Coefficient)
- Return: MAE and Spearman IC
- Volatility: MAE
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import matthews_corrcoef, mean_absolute_error

from src.data_loader import (
    FEATURE_COLUMNS_V1,
    FoldSplit,
    WalkForwardConfig,
    generate_walk_forward_folds,
    load_snapshot,
)

VOL_PERSISTENCE_COL = "nvda_realized_vol_5d"
VOL_PERSISTENCE_IDX = FEATURE_COLUMNS_V1.index(VOL_PERSISTENCE_COL)


@dataclass
class FoldMetrics:
    fold_id: int
    test_start: str
    test_end: str
    mcc_dir: float
    mae_ret: float
    spearman_ic_ret: float
    mae_vol: float


@dataclass
class BenchmarkResult:
    run_id: str
    model_name: str
    n_folds: int
    mcc_dir_mean: float
    mcc_dir_std: float
    mae_ret_mean: float
    mae_ret_std: float
    spearman_ic_mean: float
    spearman_ic_std: float
    mae_vol_mean: float
    mae_vol_std: float
    folds: List[FoldMetrics]


def safe_spearman_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank IC; returns 0.0 if either array is constant."""
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        return 0.0
    corr, _ = spearmanr(y_true, y_pred)
    if np.isnan(corr):
        return 0.0
    return float(corr)


def safe_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Matthews Correlation Coefficient safely without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val = matthews_corrcoef(y_true, y_pred)
    return 0.0 if np.isnan(val) else float(val)


def _predict_bm00(fold: FoldSplit) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BM-00: Naïve / Buy & Hold + Volatility Persistence."""
    n_test = len(fold.test_idx)
    pred_dir = np.ones(n_test, dtype=np.int64)
    pred_ret = np.full(n_test, float(np.mean(fold.y_train["ret"])), dtype=np.float64)
    pred_vol = np.clip(fold.X_test_raw[:, VOL_PERSISTENCE_IDX], 1e-6, None)
    return pred_dir, pred_ret, pred_vol


def _predict_bm01(fold: FoldSplit) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BM-01: Linear (LogisticRegression + HuberRegressor), tuned on Val."""
    # Direction: LogisticRegression (use alpha=1/C on sklearn>=1.10 to avoid FutureWarning)
    best_clf = None
    best_mcc = -2.0
    for c_val in (0.01, 0.1, 1.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            clf.fit(fold.X_train, fold.y_train["dir"])
        val_pred = clf.predict(fold.X_val)
        score = safe_mcc(fold.y_val["dir"], val_pred)
        if score > best_mcc:
            best_mcc = score
            best_clf = clf
    pred_dir = best_clf.predict(fold.X_test)

    # Return: HuberRegressor
    best_ret_reg = None
    best_ret_mae = float("inf")
    for alpha in (0.01, 0.1, 1.0, 10.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = HuberRegressor(alpha=alpha, max_iter=1000)
            reg.fit(fold.X_train, fold.y_train["ret"])
        val_pred = reg.predict(fold.X_val)
        mae = float(mean_absolute_error(fold.y_val["ret"], val_pred))
        if mae < best_ret_mae:
            best_ret_mae = mae
            best_ret_reg = reg
    pred_ret = best_ret_reg.predict(fold.X_test)

    # Volatility: HuberRegressor (clipped positive)
    best_vol_reg = None
    best_vol_mae = float("inf")
    for alpha in (0.01, 0.1, 1.0, 10.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = HuberRegressor(alpha=alpha, max_iter=1000)
            reg.fit(fold.X_train, fold.y_train["vol"])
        val_pred = np.clip(reg.predict(fold.X_val), 1e-6, None)
        mae = float(mean_absolute_error(fold.y_val["vol"], val_pred))
        if mae < best_vol_mae:
            best_vol_mae = mae
            best_vol_reg = reg
    pred_vol = np.clip(best_vol_reg.predict(fold.X_test), 1e-6, None)

    return pred_dir, pred_ret, pred_vol


def _predict_bm02(fold: FoldSplit) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BM-02: HistGradientBoosting (Classifier & Regressors), tuned on Val."""
    grid = (
        (3, 1.0),
        (5, 1.0),
        (3, 5.0),
    )

    # Direction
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
        clf.fit(fold.X_train, fold.y_train["dir"])
        val_pred = clf.predict(fold.X_val)
        score = safe_mcc(fold.y_val["dir"], val_pred)
        if score > best_mcc:
            best_mcc = score
            best_clf = clf
    pred_dir = best_clf.predict(fold.X_test)

    # Return
    best_ret_reg = None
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
        reg.fit(fold.X_train, fold.y_train["ret"])
        val_pred = reg.predict(fold.X_val)
        mae = float(mean_absolute_error(fold.y_val["ret"], val_pred))
        if mae < best_ret_mae:
            best_ret_mae = mae
            best_ret_reg = reg
    pred_ret = best_ret_reg.predict(fold.X_test)

    # Volatility
    best_vol_reg = None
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
        reg.fit(fold.X_train, fold.y_train["vol"])
        val_pred = np.clip(reg.predict(fold.X_val), 1e-6, None)
        mae = float(mean_absolute_error(fold.y_val["vol"], val_pred))
        if mae < best_vol_mae:
            best_vol_mae = mae
            best_vol_reg = reg
    pred_vol = np.clip(best_vol_reg.predict(fold.X_test), 1e-6, None)

    return pred_dir, pred_ret, pred_vol


def evaluate_model(
    run_id: str,
    model_name: str,
    folds: Sequence[FoldSplit],
    predictor: Callable[[FoldSplit], Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> BenchmarkResult:
    """Run a predictor across all Walk-Forward folds and aggregate mean ± std."""
    fold_metrics: List[FoldMetrics] = []
    for fold in folds:
        pred_dir, pred_ret, pred_vol = predictor(fold)
        fold_metrics.append(
            FoldMetrics(
                fold_id=fold.fold_id,
                test_start=fold.test_dates[0],
                test_end=fold.test_dates[1],
                mcc_dir=safe_mcc(fold.y_test["dir"], pred_dir),
                mae_ret=float(mean_absolute_error(fold.y_test["ret"], pred_ret)),
                spearman_ic_ret=safe_spearman_ic(fold.y_test["ret"], pred_ret),
                mae_vol=float(mean_absolute_error(fold.y_test["vol"], pred_vol)),
            )
        )

    mccs = np.array([m.mcc_dir for m in fold_metrics], dtype=np.float64)
    maes_ret = np.array([m.mae_ret for m in fold_metrics], dtype=np.float64)
    ics = np.array([m.spearman_ic_ret for m in fold_metrics], dtype=np.float64)
    maes_vol = np.array([m.mae_vol for m in fold_metrics], dtype=np.float64)

    return BenchmarkResult(
        run_id=run_id,
        model_name=model_name,
        n_folds=len(fold_metrics),
        mcc_dir_mean=float(np.mean(mccs)),
        mcc_dir_std=float(np.std(mccs, ddof=1)) if len(mccs) > 1 else 0.0,
        mae_ret_mean=float(np.mean(maes_ret)),
        mae_ret_std=float(np.std(maes_ret, ddof=1)) if len(maes_ret) > 1 else 0.0,
        spearman_ic_mean=float(np.mean(ics)),
        spearman_ic_std=float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0,
        mae_vol_mean=float(np.mean(maes_vol)),
        mae_vol_std=float(np.std(maes_vol, ddof=1)) if len(maes_vol) > 1 else 0.0,
        folds=fold_metrics,
    )


def run_benchmark_suite(
    snapshot_path: str | Path,
    config: WalkForwardConfig | None = None,
) -> Tuple[List[BenchmarkResult], List[FoldSplit]]:
    """Load snapshot, construct Walk-Forward folds, and evaluate BM-00, BM-01, BM-02."""
    df = load_snapshot(snapshot_path)
    folds = generate_walk_forward_folds(df, config=config)

    results = [
        evaluate_model("BM-00", "Nivel 0: Naïve / Buy & Hold", folds, _predict_bm00),
        evaluate_model("BM-01", "Nivel 1: Logistic / Huber", folds, _predict_bm01),
        evaluate_model("BM-02", "Nivel 2: HistGradientBoosting", folds, _predict_bm02),
    ]
    return results, folds


def format_markdown_table(results: Sequence[BenchmarkResult]) -> str:
    """Format benchmark results as a Markdown comparison table."""
    lines = [
        "| Run ID | Nivel / Modelo | Pliegues | MCC (Dir) | MAE (Ret) | Spearman IC (Ret) | MAE (Vol) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.run_id}` | {r.model_name} | {r.n_folds} "
            f"| {r.mcc_dir_mean:+.4f} ± {r.mcc_dir_std:.4f} "
            f"| {r.mae_ret_mean:.5f} ± {r.mae_ret_std:.5f} "
            f"| {r.spearman_ic_mean:+.4f} ± {r.spearman_ic_std:.4f} "
            f"| {r.mae_vol_mean:.5f} ± {r.mae_vol_std:.5f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Walk-Forward benchmark suite (BM-00, BM-01, BM-02) on a Parquet snapshot."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="Path to immutable Parquet snapshot (e.g. artifacts/snapshots/features_v1.0_2026-12.parquet)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full fold-level results as JSON",
    )
    args = parser.parse_args()

    results, folds = run_benchmark_suite(args.snapshot)
    print(f"Snapshot: {args.snapshot.name}")
    print(
        f"Walk-Forward folds: {len(folds)} "
        f"(first test: {folds[0].test_dates[0]}..{folds[0].test_dates[1]}, "
        f"last test: {folds[-1].test_dates[0]}..{folds[-1].test_dates[1]})"
    )
    print()
    print(format_markdown_table(results))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "snapshot": args.snapshot.name,
            "n_folds": len(folds),
            "results": [asdict(r) for r in results],
        }
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
