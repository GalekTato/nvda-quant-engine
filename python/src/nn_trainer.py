"""Multi-Task GRU + Temporal Attention trainer under Walk-Forward validation.

Implements ADR-001, ADR-005, and ADR-006:
- Architecture: 2-layer GRU + additive Temporal Attention + 3 heads:
    * Direction: logit -> BCEWithLogitsLoss (inference outputs sigmoid probability)
    * Return: linear -> HuberLoss
    * Volatility: Softplus + eps -> PinballLoss (quantile=0.5)
- Multi-task balancing via homoscedastic Uncertainty Weighting (Kendall et al.).
- Strict Walk-Forward evaluation (32 quarterly folds, 5-day purge gap, Train-only RobustScaler).
- Causal 3D sequence construction: Train sequences stay strictly inside Train;
  Val and Test sequences look back W trading days causally using Train-fitted RobustScaler
  so evaluation covers the exact same OOS test dates as BM-02 without look-ahead bias.
- CUDA support with automatic CPU fallback, fixed seeds, gradient clipping, and Early Stopping.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_suite import (
    BenchmarkResult,
    FoldMetrics,
    format_markdown_table,
    run_benchmark_suite,
    safe_mcc,
    safe_spearman_ic,
)
from src.data_loader import (
    FEATURE_COLUMNS_V1,
    FoldSplit,
    WalkForwardConfig,
    build_sequences_3d,
    filter_labeled_rows,
    generate_walk_forward_folds,
    load_snapshot,
)


@dataclass(frozen=True)
class NNConfig:
    """Hyperparameters for Multi-Task GRU + Temporal Attention (NN-01)."""

    window_size: int = 20
    hidden_dim: int = 48
    num_layers: int = 2
    dropout: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 60
    patience: int = 10
    grad_clip: float = 1.0
    huber_delta: float = 0.05
    pinball_quantile: float = 0.5
    seed: int = 42

    def __post_init__(self) -> None:
        if not (1 <= self.window_size <= 60):
            raise ValueError(f"window_size must be in [1, 60], got {self.window_size}")
        if self.hidden_dim <= 0 or self.num_layers <= 0:
            raise ValueError("hidden_dim and num_layers must be positive")
        if not (0.0 < self.pinball_quantile < 1.0):
            raise ValueError("pinball_quantile must be in (0, 1)")


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str | None = None) -> torch.device:
    """Select CUDA when available unless explicitly overridden."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TemporalAttention(nn.Module):
    """Additive temporal attention over GRU hidden states (ONNX-friendly)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, W, D)
        energy = torch.tanh(self.proj(hidden_states))
        logits = self.score(energy)  # (B, W, 1)
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(weights * hidden_states, dim=1)  # (B, D)
        return context


class MultiTaskGRUAttn(nn.Module):
    """Multi-Task GRU + Temporal Attention network with 3 heads (Dir, Ret, Vol)."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 48,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(num_features)
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.dir_head = nn.Linear(hidden_dim, 1)
        self.ret_head = nn.Linear(hidden_dim, 1)
        self.vol_head = nn.Linear(hidden_dim, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (dir_logit, ret_pred, vol_pred) each of shape (B, 1)."""
        h_in = self.input_norm(x)
        seq_out, _ = self.gru(h_in)  # (B, W, D)
        ctx = self.attention(seq_out)  # (B, D)
        last_step = seq_out[:, -1, :]  # (B, D)
        fused = self.fusion(torch.cat([ctx, last_step], dim=-1))

        dir_logit = self.dir_head(fused)
        ret_pred = self.ret_head(fused)
        vol_pred = self.softplus(self.vol_head(fused)) + 1e-6
        return dir_logit, ret_pred, vol_pred


class MultiTaskGRUInferenceWrapper(nn.Module):
    """ONNX export wrapper outputting (dir_prob, ret_pred, vol_pred) in [B, 1] float32."""

    def __init__(self, model: MultiTaskGRUAttn) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dir_logit, ret_pred, vol_pred = self.model(features)
        dir_prob = torch.sigmoid(dir_logit)
        return dir_prob, ret_pred, vol_pred


def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantile: float = 0.5,
) -> torch.Tensor:
    """Quantile (Pinball) loss for volatility forecasting."""
    diff = target - pred
    return torch.mean(torch.maximum(quantile * diff, (quantile - 1.0) * diff))


class MultiTaskUncertaintyLoss(nn.Module):
    """Kendall et al. homoscedastic uncertainty weighting for 3 tasks."""

    def __init__(
        self,
        huber_delta: float = 0.05,
        pinball_quantile: float = 0.5,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.huber = nn.HuberLoss(delta=huber_delta)
        self.pinball_quantile = pinball_quantile
        # Initialized near the natural log-scale of each task loss so all 3 tasks
        # contribute balanced gradients from epoch 1.
        self.log_vars = nn.Parameter(torch.tensor([0.0, -5.0, -4.5], dtype=torch.float32))

    def forward(
        self,
        dir_logit: torch.Tensor,
        ret_pred: torch.Tensor,
        vol_pred: torch.Tensor,
        y_dir: torch.Tensor,
        y_ret: torch.Tensor,
        y_vol: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
        loss_dir = self.bce(dir_logit, y_dir)
        loss_ret = self.huber(ret_pred, y_ret)
        loss_vol = pinball_loss(vol_pred, y_vol, quantile=self.pinball_quantile)

        clamped = torch.clamp(self.log_vars, min=-10.0, max=4.0)
        s_dir, s_ret, s_vol = clamped[0], clamped[1], clamped[2]

        weighted_dir = torch.exp(-s_dir) * loss_dir + 0.5 * s_dir
        weighted_ret = 0.5 * torch.exp(-s_ret) * loss_ret + 0.5 * s_ret
        weighted_vol = 0.5 * torch.exp(-s_vol) * loss_vol + 0.5 * s_vol

        total = weighted_dir + weighted_ret + weighted_vol
        return total, (float(loss_dir.item()), float(loss_ret.item()), float(loss_vol.item()))


def _build_indexed_causal_windows(
    X_all_scaled: np.ndarray,
    indices: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Extract causal windows `[idx - W + 1, ..., idx]` for each target index."""
    if int(indices[0]) - window_size + 1 < 0:
        raise ValueError(
            f"Cannot build causal window of size {window_size} starting at index {indices[0]}"
        )
    f = X_all_scaled.shape[1]
    X_3d = np.empty((len(indices), window_size, f), dtype=np.float32)
    for out_i, idx in enumerate(indices):
        end = int(idx) + 1
        start = end - window_size
        X_3d[out_i] = X_all_scaled[start:end]
    return X_3d


def build_causal_fold_sequences(
    X_all_raw: np.ndarray,
    fold: FoldSplit,
    window_size: int,
) -> Tuple[
    np.ndarray,
    Dict[str, np.ndarray],
    np.ndarray,
    Dict[str, np.ndarray],
    np.ndarray,
    Dict[str, np.ndarray],
]:
    """Build strictly causal 3D sequences for Train, Val, and Test of a Walk-Forward fold.

    - Train sequences stay strictly within `fold.train_idx`.
    - Val and Test sequences use `fold.scaler` (fitted on Train ONLY) and look back
      `window_size` trading days causally (`<= t`), preserving all 126 Val and 63 Test
      OOS dates for an exact apples-to-apples comparison against BM-02.
    """
    X_train_3d_f64, y_train_3d = build_sequences_3d(fold.X_train, window_size, fold.y_train)
    assert y_train_3d is not None
    X_train_3d = X_train_3d_f64.astype(np.float32)

    X_all_scaled = fold.scaler.transform(X_all_raw).astype(np.float32)
    X_val_3d = _build_indexed_causal_windows(X_all_scaled, fold.val_idx, window_size)
    X_test_3d = _build_indexed_causal_windows(X_all_scaled, fold.test_idx, window_size)

    return X_train_3d, y_train_3d, X_val_3d, fold.y_val, X_test_3d, fold.y_test


def _make_tensor_dataset(X_3d: np.ndarray, y_dict: Dict[str, np.ndarray]) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_3d, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_dict["dir"], dtype=np.float32)).unsqueeze(-1),
        torch.from_numpy(np.ascontiguousarray(y_dict["ret"], dtype=np.float32)).unsqueeze(-1),
        torch.from_numpy(np.ascontiguousarray(y_dict["vol"], dtype=np.float32)).unsqueeze(-1),
    )


def train_model_with_early_stopping(
    X_train_3d: np.ndarray,
    y_train: Dict[str, np.ndarray],
    X_val_3d: np.ndarray,
    y_val: Dict[str, np.ndarray],
    config: NNConfig,
    device: torch.device,
    fold_seed: int,
) -> Tuple[MultiTaskGRUAttn, Dict[str, float]]:
    """Train MultiTaskGRUAttn with AdamW, gradient clipping, and Val Early Stopping."""
    set_deterministic_seed(fold_seed)

    num_features = X_train_3d.shape[2]
    model = MultiTaskGRUAttn(
        num_features=num_features,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    criterion = MultiTaskUncertaintyLoss(
        huber_delta=config.huber_delta,
        pinball_quantile=config.pinball_quantile,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, config.patience // 3)
    )

    train_ds = _make_tensor_dataset(X_train_3d, y_train)
    gen = torch.Generator()
    gen.manual_seed(fold_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=gen,
        drop_last=False,
    )

    X_val_t = torch.from_numpy(np.ascontiguousarray(X_val_3d, dtype=np.float32)).to(device)
    y_val_dir_t = (
        torch.from_numpy(np.ascontiguousarray(y_val["dir"], dtype=np.float32))
        .unsqueeze(-1)
        .to(device)
    )
    y_val_ret_t = (
        torch.from_numpy(np.ascontiguousarray(y_val["ret"], dtype=np.float32))
        .unsqueeze(-1)
        .to(device)
    )
    y_val_vol_t = (
        torch.from_numpy(np.ascontiguousarray(y_val["vol"], dtype=np.float32))
        .unsqueeze(-1)
        .to(device)
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        criterion.train()
        for bx, by_dir, by_ret, by_vol in train_loader:
            bx = bx.to(device)
            by_dir = by_dir.to(device)
            by_ret = by_ret.to(device)
            by_vol = by_vol.to(device)

            optimizer.zero_grad(set_to_none=True)
            dir_logit, ret_pred, vol_pred = model(bx)
            loss, _ = criterion(dir_logit, ret_pred, vol_pred, by_dir, by_ret, by_vol)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                max_norm=config.grad_clip,
            )
            optimizer.step()

        model.eval()
        criterion.eval()
        with torch.no_grad():
            v_dir, v_ret, v_vol = model(X_val_t)
            val_loss_t, _ = criterion(v_dir, v_ret, v_vol, y_val_dir_t, y_val_ret_t, y_val_vol_t)
            val_loss = float(val_loss_t.item())

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": float(best_epoch), "best_val_loss": float(best_val_loss)}


@torch.no_grad()
def predict_nn(
    model: MultiTaskGRUAttn,
    X_3d: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference returning (dir_pred_int, dir_prob, ret_pred, vol_pred)."""
    model.eval()
    X_t = torch.from_numpy(np.ascontiguousarray(X_3d, dtype=np.float32)).to(device)
    dir_logit, ret_pred, vol_pred = model(X_t)
    dir_prob = torch.sigmoid(dir_logit).squeeze(-1).cpu().numpy().astype(np.float64)
    dir_pred = (dir_prob >= 0.5).astype(np.int64)
    ret_np = ret_pred.squeeze(-1).cpu().numpy().astype(np.float64)
    vol_np = np.clip(vol_pred.squeeze(-1).cpu().numpy().astype(np.float64), 1e-6, None)
    return dir_pred, dir_prob, ret_np, vol_np


def run_nn_walk_forward(
    snapshot_path: str | Path,
    nn_config: NNConfig | None = None,
    wf_config: WalkForwardConfig | None = None,
    device_name: str | None = None,
    verbose: bool = True,
) -> Tuple[BenchmarkResult, List[Dict[str, float]]]:
    """Evaluate NN-01 across all Walk-Forward folds on the given Parquet snapshot."""
    cfg = nn_config or NNConfig()
    device = resolve_device(device_name)

    df = load_snapshot(snapshot_path)
    labeled = filter_labeled_rows(df)
    X_all_raw = labeled.loc[:, list(FEATURE_COLUMNS_V1)].to_numpy(dtype=np.float64)
    folds = generate_walk_forward_folds(df, config=wf_config)

    if verbose:
        print(
            f"[NN-01] Device={device} | Folds={len(folds)} | W={cfg.window_size} | "
            f"hidden={cfg.hidden_dim}x{cfg.num_layers} | seed={cfg.seed}"
        )

    fold_metrics: List[FoldMetrics] = []
    fold_diagnostics: List[Dict[str, float]] = []

    for fold in folds:
        X_tr, y_tr, X_va, y_va, X_te, y_te = build_causal_fold_sequences(
            X_all_raw, fold, cfg.window_size
        )
        fold_seed = cfg.seed + fold.fold_id
        model, diag = train_model_with_early_stopping(
            X_tr, y_tr, X_va, y_va, cfg, device=device, fold_seed=fold_seed
        )
        pred_dir, _, pred_ret, pred_vol = predict_nn(model, X_te, device=device)

        mcc = safe_mcc(y_te["dir"], pred_dir)
        mae_r = float(mean_absolute_error(y_te["ret"], pred_ret))
        ic_r = safe_spearman_ic(y_te["ret"], pred_ret)
        mae_v = float(mean_absolute_error(y_te["vol"], pred_vol))
        pinball_v = 0.5 * mae_v  # exact Pinball loss for q=0.5

        fold_metrics.append(
            FoldMetrics(
                fold_id=fold.fold_id,
                test_start=fold.test_dates[0],
                test_end=fold.test_dates[1],
                mcc_dir=mcc,
                mae_ret=mae_r,
                spearman_ic_ret=ic_r,
                mae_vol=mae_v,
            )
        )
        fold_diagnostics.append(
            {
                "fold_id": float(fold.fold_id),
                "best_epoch": diag["best_epoch"],
                "best_val_loss": diag["best_val_loss"],
                "pinball_vol": pinball_v,
            }
        )
        if verbose:
            print(
                f"  Fold {fold.fold_id:02d} ({fold.test_dates[0]}..{fold.test_dates[1]}) "
                f"| ep={int(diag['best_epoch']):02d} | MCC={mcc:+.4f} "
                f"| MAE_ret={mae_r:.5f} | IC={ic_r:+.4f} | MAE_vol={mae_v:.5f}"
            )

    mccs = np.array([m.mcc_dir for m in fold_metrics], dtype=np.float64)
    maes_ret = np.array([m.mae_ret for m in fold_metrics], dtype=np.float64)
    ics = np.array([m.spearman_ic_ret for m in fold_metrics], dtype=np.float64)
    maes_vol = np.array([m.mae_vol for m in fold_metrics], dtype=np.float64)

    result = BenchmarkResult(
        run_id="NN-01",
        model_name=f"GRU+Attn Multi-Task (W={cfg.window_size}, H={cfg.hidden_dim})",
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
    return result, fold_diagnostics


def compare_nn_vs_benchmarks(
    nn_res: BenchmarkResult,
    bm02_res: BenchmarkResult,
    bm00_res: BenchmarkResult,
) -> Dict[str, Any]:
    """Compare NN-01 vs BM-02 fold-by-fold under EXPERIMENTS.md & ADR-005 gates."""
    if len(nn_res.folds) != len(bm02_res.folds):
        raise ValueError("Fold count mismatch between NN-01 and BM-02")

    n = len(nn_res.folds)
    wins_mcc = 0
    wins_mae_ret = 0
    wins_ic = 0
    wins_mae_vol = 0
    wins_composite = 0
    fold_rows: List[Dict[str, Any]] = []

    for f_nn, f_bm in zip(nn_res.folds, bm02_res.folds):
        if f_nn.test_start != f_bm.test_start or f_nn.test_end != f_bm.test_end:
            raise ValueError(
                f"Test date mismatch on fold {f_nn.fold_id}: "
                f"NN={f_nn.test_start}..{f_nn.test_end} vs BM={f_bm.test_start}..{f_bm.test_end}"
            )
        w_mcc = f_nn.mcc_dir > f_bm.mcc_dir
        w_ret = f_nn.mae_ret < f_bm.mae_ret
        w_ic = f_nn.spearman_ic_ret > f_bm.spearman_ic_ret
        w_vol = f_nn.mae_vol < f_bm.mae_vol
        # Composite fold win: wins at least 2 of the 3 primary task metrics (MCC, MAE_ret, MAE_vol)
        w_comp = (int(w_mcc) + int(w_ret) + int(w_vol)) >= 2

        wins_mcc += int(w_mcc)
        wins_mae_ret += int(w_ret)
        wins_ic += int(w_ic)
        wins_mae_vol += int(w_vol)
        wins_composite += int(w_comp)

        fold_rows.append(
            {
                "fold_id": f_nn.fold_id,
                "test_start": f_nn.test_start,
                "test_end": f_nn.test_end,
                "nn_mcc": f_nn.mcc_dir,
                "bm02_mcc": f_bm.mcc_dir,
                "nn_mae_ret": f_nn.mae_ret,
                "bm02_mae_ret": f_bm.mae_ret,
                "nn_ic": f_nn.spearman_ic_ret,
                "bm02_ic": f_bm.spearman_ic_ret,
                "nn_mae_vol": f_nn.mae_vol,
                "bm02_mae_vol": f_bm.mae_vol,
                "nn_wins_fold": w_comp,
            }
        )

    rel_mae_ret_improvement = (bm02_res.mae_ret_mean - nn_res.mae_ret_mean) / bm02_res.mae_ret_mean
    composite_win_rate = wins_composite / n

    gates = {
        "dir_mcc_gt_0_05": nn_res.mcc_dir_mean > 0.05,
        "dir_mcc_beats_bm02_by_0_03": (nn_res.mcc_dir_mean - bm02_res.mcc_dir_mean) >= 0.03,
        "ret_mae_improves_3pct_vs_bm02": rel_mae_ret_improvement >= 0.03,
        "ret_spearman_ic_gt_0_05": nn_res.spearman_ic_mean > 0.05,
        "vol_beats_bm00": nn_res.mae_vol_mean < bm00_res.mae_vol_mean,
        "vol_beats_bm02": nn_res.mae_vol_mean < bm02_res.mae_vol_mean,
        "consistency_ge_60pct": composite_win_rate >= 0.60,
    }

    # ADR-005 promotion criteria (statistical gates available in Phase 3)
    nn_promoted = (
        gates["dir_mcc_gt_0_05"]
        and gates["dir_mcc_beats_bm02_by_0_03"]
        and gates["ret_mae_improves_3pct_vs_bm02"]
        and gates["ret_spearman_ic_gt_0_05"]
        and gates["vol_beats_bm00"]
        and gates["consistency_ge_60pct"]
    )

    return {
        "n_folds": n,
        "wins_mcc": wins_mcc,
        "wins_mae_ret": wins_mae_ret,
        "wins_ic": wins_ic,
        "wins_mae_vol": wins_mae_vol,
        "wins_composite": wins_composite,
        "composite_win_rate": composite_win_rate,
        "rel_mae_ret_improvement": rel_mae_ret_improvement,
        "gates": gates,
        "champion": "NN-01" if nn_promoted else "BM-02",
        "fold_rows": fold_rows,
    }


def format_fold_comparison_markdown(comparison: Dict[str, Any]) -> str:
    """Format a fold-by-fold markdown table comparing NN-01 vs BM-02."""
    lines = [
        "| Fold | Test Window | MCC NN | MCC BM-02 | MAE Ret NN | MAE Ret BM-02 | IC NN | IC BM-02 | MAE Vol NN | MAE Vol BM-02 | Winner |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in comparison["fold_rows"]:
        winner = "NN-01" if r["nn_wins_fold"] else "BM-02"
        lines.append(
            f"| {r['fold_id']:02d} | `{r['test_start']}..{r['test_end']}` "
            f"| {r['nn_mcc']:+.4f} | {r['bm02_mcc']:+.4f} "
            f"| {r['nn_mae_ret']:.5f} | {r['bm02_mae_ret']:.5f} "
            f"| {r['nn_ic']:+.4f} | {r['bm02_ic']:+.4f} "
            f"| {r['nn_mae_vol']:.5f} | {r['bm02_mae_vol']:.5f} | **{winner}** |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate NN-01 (Multi-Task GRU + Attention) vs BM-02."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="Path to immutable Parquet snapshot",
    )
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    nn_cfg = NNConfig(
        window_size=args.window_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
    )

    bm_results, _ = run_benchmark_suite(args.snapshot)
    bm00_res = next(r for r in bm_results if r.run_id == "BM-00")
    bm02_res = next(r for r in bm_results if r.run_id == "BM-02")

    nn_res, diagnostics = run_nn_walk_forward(
        args.snapshot, nn_config=nn_cfg, device_name=args.device, verbose=True
    )
    comparison = compare_nn_vs_benchmarks(nn_res, bm02_res, bm00_res)

    print("\n=== Summary Table ===")
    print(format_markdown_table([*bm_results, nn_res]))
    print("\n=== Fold-by-Fold NN-01 vs BM-02 ===")
    print(format_fold_comparison_markdown(comparison))
    print("\n=== Promotion Gates (ADR-005) ===")
    for k, v in comparison["gates"].items():
        print(f"  {k}: {v}")
    print(
        f"Composite fold wins: {comparison['wins_composite']}/{comparison['n_folds']} "
        f"({comparison['composite_win_rate'] * 100:.1f}%)"
    )
    print(f"Champion selected: {comparison['champion']}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "snapshot": args.snapshot.name,
            "nn_config": asdict(nn_cfg),
            "benchmarks": [asdict(r) for r in bm_results],
            "nn_result": asdict(nn_res),
            "nn_diagnostics": diagnostics,
            "comparison": comparison,
        }
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
