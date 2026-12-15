"""Unit tests for data_loader.py: snapshot integrity, 5-day purge, and zero-leakage RobustScaler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    FEATURE_COLUMNS_V1,
    TARGET_COLUMNS,
    WalkForwardConfig,
    build_sequences_3d,
    filter_labeled_rows,
    generate_walk_forward_folds,
    load_snapshot,
)


def _make_synthetic_df(n_rows: int = 1200, tail_nulls: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-03-17", periods=n_rows, tz="UTC")
    data: dict[str, object] = {
        "timestamp": dates,
        "feature_set_version": ["v1.0"] * n_rows,
        "is_valid_row": [True] * n_rows,
    }
    for col in FEATURE_COLUMNS_V1:
        if col in ("days_to_next_earnings", "days_since_last_earnings"):
            data[col] = rng.integers(1, 60, size=n_rows).astype(np.int32)
        else:
            data[col] = rng.normal(loc=0.0, scale=1.0, size=n_rows).astype(np.float64)

    # Inject extreme outlier in Test region to verify RobustScaler is fit ONLY on Train
    data["nvda_log_ret_1d"] = np.asarray(data["nvda_log_ret_1d"], dtype=np.float64)
    data["nvda_log_ret_1d"][950:] = 10_000.0

    dir_vals = rng.integers(0, 2, size=n_rows).astype(float)
    ret_vals = rng.normal(0.005, 0.04, size=n_rows)
    vol_vals = np.abs(rng.normal(0.025, 0.01, size=n_rows)) + 0.005

    if tail_nulls > 0:
        dir_vals[-tail_nulls:] = np.nan
        ret_vals[-tail_nulls:] = np.nan
        vol_vals[-tail_nulls:] = np.nan

    data["target_dir_5d"] = pd.Series(dir_vals, dtype="Int16")
    data["target_ret_5d"] = ret_vals
    data["target_vol_5d"] = vol_vals

    return pd.DataFrame(data)


def test_load_snapshot_preserves_tail_nulls_and_filters_only_for_folds(tmp_path: Path) -> None:
    df = _make_synthetic_df(n_rows=1100, tail_nulls=5)
    snap_path = tmp_path / "features_v1.0_2026-12.parquet"
    df.to_parquet(snap_path, index=False)

    loaded = load_snapshot(snap_path)
    assert len(loaded) == 1100
    assert loaded["target_dir_5d"].isna().sum() == 5

    labeled = filter_labeled_rows(loaded)
    assert len(labeled) == 1095
    assert labeled[list(TARGET_COLUMNS)].notna().all().all()


def test_walk_forward_enforces_five_day_purge_and_chronological_order() -> None:
    df = _make_synthetic_df(n_rows=1200, tail_nulls=5)
    cfg = WalkForwardConfig(
        train_size=756,
        val_size=126,
        test_size=63,
        step_size=63,
        purge_gap=5,
        expanding=True,
    )
    folds = generate_walk_forward_folds(df, config=cfg)
    assert len(folds) >= 3

    for fold in folds:
        # Strict 5-trading-day purge gap: index distance >= purge_gap + 1
        assert fold.val_idx[0] - fold.train_idx[-1] == cfg.purge_gap + 1
        assert fold.test_idx[0] - fold.val_idx[-1] == cfg.purge_gap + 1
        # No index overlap
        assert len(set(fold.train_idx) & set(fold.val_idx)) == 0
        assert len(set(fold.val_idx) & set(fold.test_idx)) == 0
        assert len(set(fold.train_idx) & set(fold.test_idx)) == 0
        # No NULL targets inside folds
        for split_y in (fold.y_train, fold.y_val, fold.y_test):
            assert np.isfinite(split_y["ret"]).all()
            assert np.isfinite(split_y["vol"]).all()


def test_robust_scaler_fit_strictly_on_train_zero_leakage() -> None:
    df = _make_synthetic_df(n_rows=1200, tail_nulls=5)
    folds = generate_walk_forward_folds(df)
    first_fold = folds[0]

    # Fold 0 train ends at 756, before the 10_000.0 outlier injected at index 950.
    # Therefore scaler center & scale for column 0 must match exact median & IQR of X_train_raw only.
    expected_median = np.median(first_fold.X_train_raw, axis=0)
    expected_q75 = np.percentile(first_fold.X_train_raw, 75, axis=0)
    expected_q25 = np.percentile(first_fold.X_train_raw, 25, axis=0)
    expected_iqr = expected_q75 - expected_q25

    np.testing.assert_allclose(first_fold.scaler.center_, expected_median, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(first_fold.scaler.scale_, expected_iqr, rtol=1e-12, atol=1e-12)
    # Center of col 0 must stay near 0 (not pulled by the 10_000.0 values in Test)
    assert abs(first_fold.scaler.center_[0]) < 1.0


def test_walk_forward_rejects_purge_gap_less_than_five() -> None:
    with pytest.raises(ValueError, match="purge_gap"):
        WalkForwardConfig(purge_gap=4)


def test_build_sequences_3d_is_causal_and_aligned() -> None:
    X = np.arange(30, dtype=np.float64).reshape(10, 3)
    y = {
        "dir": np.arange(10, dtype=np.int64),
        "ret": np.arange(10, dtype=np.float64),
        "vol": np.arange(10, dtype=np.float64),
    }
    X_3d, y_aligned = build_sequences_3d(X, window_size=4, y_dict=y)
    assert X_3d.shape == (7, 4, 3)
    assert y_aligned is not None
    assert len(y_aligned["dir"]) == 7
    # First sequence covers rows 0..3 and predicts target at index 3
    np.testing.assert_array_equal(X_3d[0], X[0:4])
    assert y_aligned["dir"][0] == 3
    # Last sequence covers rows 6..9 and predicts target at index 9
    np.testing.assert_array_equal(X_3d[-1], X[6:10])
    assert y_aligned["dir"][-1] == 9


def test_real_snapshot_if_present() -> None:
    snap_path = Path("artifacts/snapshots/features_v1.0_2026-12.parquet")
    if not snap_path.exists():
        pytest.skip("Real Parquet snapshot not present in current working directory")

    df = load_snapshot(snap_path)
    assert len(df) == 2954
    assert df["target_dir_5d"].isna().sum() == 5
    labeled = filter_labeled_rows(df)
    assert len(labeled) == 2949
    folds = generate_walk_forward_folds(df)
    assert len(folds) >= 25
