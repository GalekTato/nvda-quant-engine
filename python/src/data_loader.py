"""Parquet snapshot loader, Walk-Forward splitter with 5-day purge, and 2D/3D builders.

Implements ADR-006:
- Reads immutable Parquet snapshots exported by Rust's `feature-engine` (all `is_valid_row = true` rows).
- Filters rows with NULL `target_*_5d` ONLY when constructing Walk-Forward folds.
- Enforces a 5-trading-day purge gap between Train -> Val and Val -> Test.
- Fits `RobustScaler` strictly on Train within each fold (zero leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

FEATURE_COLUMNS_V1: Tuple[str, ...] = (
    # A. Market & Technical NVDA (14)
    "nvda_log_ret_1d",
    "nvda_log_ret_5d",
    "nvda_log_ret_20d",
    "nvda_dist_sma20",
    "nvda_dist_sma50",
    "nvda_realized_vol_5d",
    "nvda_realized_vol_20d",
    "nvda_atr_norm_14d",
    "nvda_garman_klass_vol",
    "nvda_rsi_14",
    "nvda_macd_line",
    "nvda_macd_hist",
    "nvda_bb_pos_20",
    "nvda_rel_vol_20d",
    # B. Semiconductors Ecosystem & Indices (10)
    "tsm_ret_5d",
    "asml_ret_5d",
    "amd_ret_5d",
    "intc_ret_5d",
    "msft_ret_5d",
    "meta_ret_5d",
    "soxx_ret_5d",
    "qqq_ret_5d",
    "corr_nvda_soxx_20d",
    "corr_nvda_qqq_20d",
    # C. Macroeconomics — FRED & Market (6)
    "vix_level",
    "vix_chg_5d",
    "us10y_level",
    "us10y_chg_5d",
    "fed_funds_rate",
    "cpi_yoy",
    # D. Fundamentals & Calendar — SEC EDGAR (8)
    "days_to_next_earnings",
    "days_since_last_earnings",
    "last_eps_surprise_pct",
    "last_yoy_rev_growth",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
)

TARGET_COLUMNS: Tuple[str, ...] = (
    "target_dir_5d",
    "target_ret_5d",
    "target_vol_5d",
)

METADATA_COLUMNS: Tuple[str, ...] = (
    "timestamp",
    "feature_set_version",
    "is_valid_row",
)


@dataclass(frozen=True)
class WalkForwardConfig:
    """Walk-Forward validation parameters (trading days) per ADR-006."""

    train_size: int = 756  # ~3 years (3 * 252)
    val_size: int = 126  # ~6 months (126 trading days)
    test_size: int = 63  # ~3 months / 1 quarter (63 trading days)
    step_size: int = 63  # Quarterly progression
    purge_gap: int = 5  # 5-trading-day purge for t+5 target overlap
    expanding: bool = True  # Expanding training window (starts at 3 years)

    def __post_init__(self) -> None:
        if self.purge_gap < 5:
            raise ValueError(f"purge_gap must be >= 5 for t+5 horizon, got {self.purge_gap}")
        if self.train_size <= 0 or self.val_size <= 0 or self.test_size <= 0 or self.step_size <= 0:
            raise ValueError("All window sizes and step_size must be positive integers")


@dataclass
class FoldSplit:
    """A single Walk-Forward fold with Train-isolated RobustScaler."""

    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_dates: Tuple[str, str]
    val_dates: Tuple[str, str]
    test_dates: Tuple[str, str]
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    y_train: Dict[str, np.ndarray]
    y_val: Dict[str, np.ndarray]
    y_test: Dict[str, np.ndarray]
    scaler: RobustScaler


def load_snapshot(path: str | Path) -> pd.DataFrame:
    """Load and validate an immutable Parquet snapshot from `feature-engine`.

    Preserves all `is_valid_row == True` rows, including the trailing 5 sessions
    with NULL `target_*_5d`.
    """
    snapshot_path = Path(path)
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Parquet snapshot not found: {snapshot_path}")

    df = pd.read_parquet(snapshot_path)

    required_cols = set(METADATA_COLUMNS) | set(FEATURE_COLUMNS_V1) | set(TARGET_COLUMNS)
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Snapshot missing required columns: {missing}")

    if df.empty:
        raise ValueError("Snapshot is empty")

    if not bool(df["is_valid_row"].all()):
        raise ValueError("Snapshot contains rows with is_valid_row != True")

    ts = pd.to_datetime(df["timestamp"], utc=True)
    if not ts.is_monotonic_increasing or not ts.is_unique:
        raise ValueError("Snapshot timestamps must be strictly increasing and unique")
    df = df.copy()
    df["timestamp"] = ts

    feature_matrix = df.loc[:, list(FEATURE_COLUMNS_V1)].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Snapshot contains NaN or Inf in feature columns")

    return df.reset_index(drop=True)


def filter_labeled_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Filter out rows where any `target_*_5d` column is NULL.

    Called exclusively when building supervised Walk-Forward folds.
    """
    mask = df.loc[:, list(TARGET_COLUMNS)].notna().all(axis=1)
    labeled = df.loc[mask].copy().reset_index(drop=True)
    if labeled.empty:
        raise ValueError("No labeled rows remain after filtering NULL targets")
    return labeled


def _extract_targets(df: pd.DataFrame, idx: np.ndarray) -> Dict[str, np.ndarray]:
    sub = df.iloc[idx]
    return {
        "dir": sub["target_dir_5d"].to_numpy(dtype=np.int64),
        "ret": sub["target_ret_5d"].to_numpy(dtype=np.float64),
        "vol": sub["target_vol_5d"].to_numpy(dtype=np.float64),
    }


def _date_range(timestamps: pd.Series, idx: np.ndarray) -> Tuple[str, str]:
    start = timestamps.iloc[int(idx[0])].strftime("%Y-%m-%d")
    end = timestamps.iloc[int(idx[-1])].strftime("%Y-%m-%d")
    return (start, end)


def generate_walk_forward_folds(
    df: pd.DataFrame,
    config: WalkForwardConfig | None = None,
    feature_columns: Tuple[str, ...] = FEATURE_COLUMNS_V1,
) -> List[FoldSplit]:
    """Build Walk-Forward folds with 5-day purge and Train-only RobustScaler.

    Automatically filters out trailing rows with NULL targets before slicing.
    """
    cfg = config or WalkForwardConfig()
    labeled = filter_labeled_rows(df)
    n = len(labeled)

    X_all = labeled.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    timestamps = labeled["timestamp"]

    folds: List[FoldSplit] = []
    fold_id = 0
    k = 0
    while True:
        train_start = 0 if cfg.expanding else k * cfg.step_size
        train_end = cfg.train_size + k * cfg.step_size
        val_start = train_end + cfg.purge_gap
        val_end = val_start + cfg.val_size
        test_start = val_end + cfg.purge_gap
        test_end = test_start + cfg.test_size

        if test_end > n:
            break

        train_idx = np.arange(train_start, train_end, dtype=np.int64)
        val_idx = np.arange(val_start, val_end, dtype=np.int64)
        test_idx = np.arange(test_start, test_end, dtype=np.int64)

        X_train_raw = X_all[train_idx]
        X_val_raw = X_all[val_idx]
        X_test_raw = X_all[test_idx]

        # Fit RobustScaler strictly on Train only (ADR-006)
        scaler = RobustScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_val = scaler.transform(X_val_raw)
        X_test = scaler.transform(X_test_raw)

        folds.append(
            FoldSplit(
                fold_id=fold_id,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                train_dates=_date_range(timestamps, train_idx),
                val_dates=_date_range(timestamps, val_idx),
                test_dates=_date_range(timestamps, test_idx),
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                X_train_raw=X_train_raw,
                X_val_raw=X_val_raw,
                X_test_raw=X_test_raw,
                y_train=_extract_targets(labeled, train_idx),
                y_val=_extract_targets(labeled, val_idx),
                y_test=_extract_targets(labeled, test_idx),
                scaler=scaler,
            )
        )
        fold_id += 1
        k += 1

    if not folds:
        raise ValueError(
            f"Not enough labeled rows ({n}) to form even one Walk-Forward fold "
            f"(minimum required: {cfg.train_size + cfg.val_size + cfg.test_size + 2 * cfg.purge_gap})"
        )

    return folds


def build_sequences_3d(
    X_2d: np.ndarray,
    window_size: int,
    y_dict: Dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray] | None]:
    """Convert a 2D feature matrix (N, F) into causal 3D windows (N - W + 1, W, F).

    Sequence `i` covers rows `[i, i + W - 1]` and aligns with target at index `i + W - 1`.
    """
    if X_2d.ndim != 2:
        raise ValueError(f"Expected 2D array (N, F), got shape {X_2d.shape}")
    n, f = X_2d.shape
    if window_size < 1 or window_size > n:
        raise ValueError(f"window_size must be in [1, {n}], got {window_size}")

    n_seq = n - window_size + 1
    X_3d = np.empty((n_seq, window_size, f), dtype=X_2d.dtype)
    for i in range(n_seq):
        X_3d[i] = X_2d[i : i + window_size]

    if y_dict is None:
        return X_3d, None

    y_aligned = {k: v[window_size - 1 :] for k, v in y_dict.items()}
    return X_3d, y_aligned


def iter_walk_forward_folds(
    path: str | Path,
    config: WalkForwardConfig | None = None,
) -> Iterator[FoldSplit]:
    """Convenience generator: load snapshot and yield Walk-Forward folds."""
    df = load_snapshot(path)
    yield from generate_walk_forward_folds(df, config=config)
