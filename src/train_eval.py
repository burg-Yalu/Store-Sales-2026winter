"""Train and evaluate 4 model families on a strict 16-day time-series split.

Models evaluated:
  1. Ridge Regression (linear baseline with standardized numeric + one-hot categoricals)
  2. Random Forest Regressor (Bagging ensemble)
  3. LightGBM Regressor (Gradient Boosted Decision Trees)
  4. PyTorch TemporalCNNNet (1D-CNN over 14-day lag sequence + Entity Embeddings + Residual MLP)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import font_manager
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import build_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

VAL_START = "2017-07-31"
VAL_END = "2017-08-15"
SEED = 42


def configure_matplotlib() -> None:
    """Configure matplotlib with CJK font support and 300dpi publication style."""
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for font_path in font_candidates:
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Serif CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def select_lowest_load_gpu() -> dict:
    """Query nvidia-smi and pick the GPU with maximum free memory to avoid OOM."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        candidates = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                candidates.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "free_mb": int(parts[2]),
                        "total_mb": int(parts[3]),
                        "util_pct": int(parts[4]),
                    }
                )
        if candidates:
            best = max(candidates, key=lambda x: (x["free_mb"], -x["util_pct"]))
            return best
    except Exception as exc:
        print(f"[GPU] nvidia-smi unavailable ({exc}), falling back to CPU/default.")
    return {"index": -1, "name": "CPU", "free_mb": 0, "total_mb": 0, "util_pct": 0}


def compute_rmsle(y_true_sales: np.ndarray, y_pred_log1p: np.ndarray) -> float:
    """Compute exact Kaggle RMSLE after clipping predicted sales at 0."""
    y_pred_sales = np.maximum(0.0, np.expm1(y_pred_log1p.astype(np.float64)))
    y_true_clean = np.maximum(0.0, y_true_sales.astype(np.float64))
    return float(np.sqrt(np.mean((np.log1p(y_pred_sales) - np.log1p(y_true_clean)) ** 2)))


def eval_predictions(y_true_sales: np.ndarray, y_pred_log1p: np.ndarray) -> dict:
    """Compute RMSLE, MAE, and RMSE on sales scale."""
    y_pred_sales = np.maximum(0.0, np.expm1(y_pred_log1p.astype(np.float64)))
    y_true_clean = np.maximum(0.0, y_true_sales.astype(np.float64))
    return {
        "rmsle": compute_rmsle(y_true_clean, y_pred_log1p),
        "mae_sales": float(mean_absolute_error(y_true_clean, y_pred_sales)),
        "rmse_sales": float(root_mean_squared_error(y_true_clean, y_pred_sales)),
    }


def _prepare_ridge_matrices(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    scaler: StandardScaler | None = None,
    ohe: OneHotEncoder | None = None,
):
    ohe_cols = cat_cols + ["dayofweek"]
    x_num_tr = train_df[num_cols].to_numpy(dtype=np.float32)
    x_num_ev = eval_df[num_cols].to_numpy(dtype=np.float32)

    if scaler is None:
        scaler = StandardScaler()
        x_num_tr = scaler.fit_transform(x_num_tr)
    else:
        x_num_tr = scaler.transform(x_num_tr)
    x_num_ev = scaler.transform(x_num_ev)

    if ohe is None:
        ohe = OneHotEncoder(sparse_output=True, handle_unknown="ignore", dtype=np.float32)
        x_cat_tr = ohe.fit_transform(train_df[ohe_cols])
    else:
        x_cat_tr = ohe.transform(train_df[ohe_cols])
    x_cat_ev = ohe.transform(eval_df[ohe_cols])

    x_tr = sparse.hstack([sparse.csr_matrix(x_num_tr), x_cat_tr], format="csr")
    x_ev = sparse.hstack([sparse.csr_matrix(x_num_ev), x_cat_ev], format="csr")
    return x_tr, x_ev, scaler, ohe


def train_predict_ridge(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    alpha: float = 20.0,
) -> tuple[np.ndarray, float, float, dict]:
    """Train Ridge Regression on log1p(sales) and return eval predictions."""
    t0 = time.perf_counter()
    x_tr, x_ev, _, _ = _prepare_ridge_matrices(train_df, eval_df, num_cols, cat_cols)
    y_tr = train_df["log1p_sales"].to_numpy(dtype=np.float32)

    model = Ridge(alpha=alpha, solver="lsqr", max_iter=1000, tol=1e-4)
    model.fit(x_tr, y_tr)
    train_time = time.perf_counter() - t0

    t_inf = time.perf_counter()
    preds = model.predict(x_ev).astype(np.float64)
    infer_time = time.perf_counter() - t_inf

    info = {
        "alpha": alpha,
        "solver": "lsqr",
        "num_design_features": int(x_tr.shape[1]),
    }
    return preds, train_time, infer_time, info


def train_predict_rf(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, float, float, dict]:
    """Train Random Forest Regressor (Bagging) with bounded subsample per tree."""
    t0 = time.perf_counter()
    x_tr = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = train_df["log1p_sales"].to_numpy(dtype=np.float32)
    x_ev = eval_df[feature_cols].to_numpy(dtype=np.float32)

    params = {
        "n_estimators": 120,
        "max_depth": 16,
        "min_samples_leaf": 10,
        "max_features": 0.6,
        "max_samples": 250_000,
        "n_jobs": 32,
        "random_state": SEED,
    }
    model = RandomForestRegressor(**params)
    model.fit(x_tr, y_tr)
    train_time = time.perf_counter() - t0

    t_inf = time.perf_counter()
    preds = model.predict(x_ev).astype(np.float64)
    infer_time = time.perf_counter() - t_inf

    return preds, train_time, infer_time, params


def train_predict_lgbm(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame | None,
    feature_cols: list[str],
    cat_cols: list[str],
    n_estimators: int = 2500,
) -> tuple[lgb.LGBMRegressor, np.ndarray | None, float, float, dict]:
    """Train LightGBM Regressor; uses early stopping if eval_df is provided."""
    t0 = time.perf_counter()
    x_tr = train_df[feature_cols]
    y_tr = train_df["log1p_sales"].to_numpy(dtype=np.float32)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_estimators": n_estimators,
        "n_jobs": 32,
        "random_state": SEED,
        "verbose": -1,
    }
    model = lgb.LGBMRegressor(**params)

    if eval_df is not None:
        x_ev = eval_df[feature_cols]
        y_ev = eval_df["log1p_sales"].to_numpy(dtype=np.float32)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_ev, y_ev)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )
        train_time = time.perf_counter() - t0

        t_inf = time.perf_counter()
        preds = model.predict(x_ev).astype(np.float64)
        infer_time = time.perf_counter() - t_inf
        best_iter = int(model.best_iteration_ or n_estimators)
    else:
        model.fit(x_tr, y_tr, categorical_feature=cat_cols)
        train_time = time.perf_counter() - t0
        preds = None
        infer_time = 0.0
        best_iter = n_estimators

    info = {**params, "best_iteration": best_iter}
    return model, preds, train_time, infer_time, info


class ResidualMLPBlock(nn.Module):
    """Residual fully-connected block with LayerNorm and GELU."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TemporalCNNNet(nn.Module):
    """Hybrid 1D-CNN + Entity Embedding + Residual MLP for multi-series forecasting."""

    def __init__(
        self,
        num_tabular_features: int,
        cat_cardinalities: dict[str, int],
        cat_cols: list[str],
    ) -> None:
        super().__init__()
        self.cat_cols = cat_cols
        emb_dims = {
            "store_nbr_id": 16,
            "family_id": 16,
            "city_id": 8,
            "state_id": 6,
            "store_type_id": 4,
            "cluster_id": 6,
        }
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cat_cardinalities[c], emb_dims.get(c, 8)) for c in cat_cols]
        )
        total_emb_dim = sum(emb_dims.get(c, 8) for c in cat_cols)

        # 1D-CNN over (B, 2, 14): chronological 14-day sales + promotion sequence
        self.conv_net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        # Global AvgPool + Global MaxPool -> 128 dims
        temporal_dim = 128

        in_dim = temporal_dim + total_emb_dim + num_tabular_features
        hidden_dim = 256
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.res_block = ResidualMLPBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(
        self, x_seq: torch.Tensor, x_cat: torch.Tensor, x_num: torch.Tensor
    ) -> torch.Tensor:
        h_seq = self.conv_net(x_seq)
        h_avg = h_seq.mean(dim=-1)
        h_max = h_seq.amax(dim=-1)
        h_temp = torch.cat([h_avg, h_max], dim=1)

        h_emb = torch.cat(
            [emb(x_cat[:, idx]) for idx, emb in enumerate(self.embeddings)], dim=1
        )
        h = torch.cat([h_temp, h_emb, x_num], dim=1)
        h = self.input_proj(h)
        h = self.res_block(h)
        return self.head(h).squeeze(-1)


def _extract_torch_tensors(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    seq_sales_cols: list[str],
    seq_promo_cols: list[str],
    scaler: StandardScaler | None = None,
):
    x_num_raw = df[num_cols].to_numpy(dtype=np.float32)
    if scaler is None:
        scaler = StandardScaler()
        x_num = scaler.fit_transform(x_num_raw).astype(np.float32)
    else:
        x_num = scaler.transform(x_num_raw).astype(np.float32)

    x_seq_sales = df[seq_sales_cols].to_numpy(dtype=np.float32)
    x_seq_promo = df[seq_promo_cols].to_numpy(dtype=np.float32)
    x_seq = np.stack([x_seq_sales, x_seq_promo], axis=1)  # (N, 2, 14)
    x_cat = df[cat_cols].to_numpy(dtype=np.int64)
    return x_seq, x_cat, x_num, scaler


def train_predict_torch(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    metadata: dict,
    gpu_info: dict,
    epochs: int = 15,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    eval_has_labels: bool = True,
) -> tuple[np.ndarray, float, float, dict]:
    """Train PyTorch 1D-CNN + Entity Embedding network on lowest-load GPU."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if gpu_info["index"] >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_info['index']}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    t0 = time.perf_counter()
    num_cols = metadata["num_cols"]
    cat_cols = metadata["cat_cols"]
    seq_sales_cols = metadata["seq_sales_cols"]
    seq_promo_cols = metadata["seq_promo_cols"]

    x_seq_tr, x_cat_tr, x_num_tr, scaler = _extract_torch_tensors(
        train_df, num_cols, cat_cols, seq_sales_cols, seq_promo_cols
    )
    y_tr_np = train_df["log1p_sales"].to_numpy(dtype=np.float32)

    x_seq_ev, x_cat_ev, x_num_ev, _ = _extract_torch_tensors(
        eval_df, num_cols, cat_cols, seq_sales_cols, seq_promo_cols, scaler=scaler
    )
    n_eval = len(eval_df)
    y_ev_sales = eval_df["sales"].to_numpy(dtype=np.float64) if eval_has_labels else None

    # Move dataset to selected GPU directly (~850 MB total -> fast training, <2 GB VRAM)
    t_seq_tr = torch.from_numpy(x_seq_tr).to(device)
    t_cat_tr = torch.from_numpy(x_cat_tr).to(device)
    t_num_tr = torch.from_numpy(x_num_tr).to(device)
    t_y_tr = torch.from_numpy(y_tr_np).to(device)

    t_seq_ev = torch.from_numpy(x_seq_ev).to(device)
    t_cat_ev = torch.from_numpy(x_cat_ev).to(device)
    t_num_ev = torch.from_numpy(x_num_ev).to(device)

    model = TemporalCNNNet(
        num_tabular_features=len(num_cols),
        cat_cardinalities=metadata["cat_cardinalities"],
        cat_cols=cat_cols,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    n_train = len(y_tr_np)
    best_rmsle = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            out = model(t_seq_tr[idx], t_cat_tr[idx], t_num_tr[idx])
            loss = criterion(out, t_y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if eval_has_labels and y_ev_sales is not None:
            model.eval()
            with torch.no_grad():
                val_preds = []
                for start in range(0, n_eval, batch_size):
                    val_preds.append(
                        model(
                            t_seq_ev[start : start + batch_size],
                            t_cat_ev[start : start + batch_size],
                            t_num_ev[start : start + batch_size],
                        )
                        .cpu()
                        .numpy()
                    )
                val_pred_log1p = np.concatenate(val_preds)
            epoch_rmsle = compute_rmsle(y_ev_sales, val_pred_log1p)
            if epoch_rmsle < best_rmsle:
                best_rmsle = epoch_rmsle
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    model.eval()
    t_inf = time.perf_counter()
    with torch.no_grad():
        final_preds = []
        for start in range(0, n_eval, batch_size):
            final_preds.append(
                model(
                    t_seq_ev[start : start + batch_size],
                    t_cat_ev[start : start + batch_size],
                    t_num_ev[start : start + batch_size],
                )
                .cpu()
                .numpy()
            )
        preds = np.concatenate(final_preds).astype(np.float64)
    infer_time = time.perf_counter() - t_inf

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )
    del t_seq_tr, t_cat_tr, t_num_tr, t_y_tr, t_seq_ev, t_cat_ev, t_num_ev, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "architecture": "TemporalCNNNet (2xConv1d + EntityEmbeddings + ResidualMLP)",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "optimizer": "AdamW",
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
    }
    return preds, train_time, infer_time, info


def _plot_model_comparison(results: list[dict]) -> Path:
    """Save Figure 2: Validation RMSLE and Training Time comparison across 4 models."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    plt.subplots_adjust(wspace=0.28)

    names = [r["display_name"] for r in results]
    rmsles = [r["val_rmsle"] for r in results]
    times = [r["train_time_sec"] for r in results]
    best_idx = int(np.argmin(rmsles))
    colors = ["#2a9d8f" if i == best_idx else "#457b9d" for i in range(len(results))]

    # Left: Validation RMSLE
    ax = axes[0]
    bars = ax.bar(names, rmsles, color=colors, edgecolor="#222222", linewidth=0.8, width=0.55)
    for idx, (bar, val) in enumerate(zip(bars, rmsles)):
        label = f"{val:.4f}" + (" (最优)" if idx == best_idx else "")
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(rmsles) * 0.015,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if idx == best_idx else "normal",
        )
    ax.set_title("(a) 验证集 RMSLE 对比（越低越好）", fontweight="bold", fontsize=12)
    ax.set_ylabel("RMSLE")
    ax.set_ylim(0, max(rmsles) * 1.16)
    ax.tick_params(axis="x", rotation=12)

    # Right: Training time
    ax = axes[1]
    time_colors = ["#e76f51" if t == max(times) else "#3d5a80" for t in times]
    bars_t = ax.bar(names, times, color=time_colors, edgecolor="#222222", linewidth=0.8, width=0.55)
    for bar, val in zip(bars_t, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(times) * 0.018,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_title("(b) 模型训练耗时对比（秒）", fontweight="bold", fontsize=12)
    ax.set_ylabel("训练耗时（秒）")
    ax.set_ylim(0, max(times) * 1.18)
    ax.tick_params(axis="x", rotation=12)

    fig.suptitle(
        "四类模型在验证集（2017-07-31 至 2017-08-15）上的精度与效率对比",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    out_path = FIGURES_DIR / "fig2_model_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_prediction_curves(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    preds_map: dict[str, np.ndarray],
) -> tuple[Path, list[dict]]:
    """Save Figure 3: Predicted vs Actual curves for 4 representative store-family pairs."""
    target_pairs = [
        (44, "GROCERY I", "门店44 - 杂货(GROCERY I)"),
        (1, "BEVERAGES", "门店1 - 饮品(BEVERAGES)"),
        (3, "PRODUCE", "门店3 - 生鲜蔬果(PRODUCE)"),
        (45, "DAIRY", "门店45 - 乳制品(DAIRY)"),
    ]
    eval_dates = pd.to_datetime(eval_df["date"]).dt.strftime("%m-%d")
    eval_with_preds = eval_df[["date", "store_nbr", "family", "sales"]].copy()
    for m_key, pred_log in preds_map.items():
        eval_with_preds[m_key] = np.maximum(0.0, np.expm1(pred_log))

    # Include 7 days prior actuals for context
    hist_start = pd.Timestamp(VAL_START) - pd.Timedelta(days=7)
    hist_df = train_df.loc[
        (train_df["date"] >= hist_start) & (train_df["date"] < pd.Timestamp(VAL_START)),
        ["date", "store_nbr", "family", "sales"],
    ].copy()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    plt.subplots_adjust(hspace=0.36, wspace=0.20)

    style_map = {
        "Ridge": ("#9a8c98", "--", 1.5, "Ridge 线性基线"),
        "RandomForest": ("#e9c46a", "-.", 1.7, "Random Forest"),
        "PyTorch_1DCNN": ("#e76f51", ":", 2.0, "PyTorch 1D-CNN"),
        "LightGBM": ("#2a9d8f", "-", 2.3, "LightGBM (GBDT)"),
    }

    series_metrics = []
    for ax, (s_nbr, fam, title_cn) in zip(axes.flat, target_pairs):
        h_sub = hist_df[(hist_df["store_nbr"] == s_nbr) & (hist_df["family"] == fam)].sort_values("date")
        e_sub = eval_with_preds[
            (eval_with_preds["store_nbr"] == s_nbr) & (eval_with_preds["family"] == fam)
        ].sort_values("date")

        full_actual = pd.concat([h_sub, e_sub[["date", "sales"]]], ignore_index=True)
        ax.plot(
            full_actual["date"],
            full_actual["sales"],
            color="#1d3557",
            linewidth=2.3,
            marker="o",
            markersize=3.5,
            label="真实销量 (Actual)",
            zorder=5,
        )
        ax.axvline(pd.Timestamp(VAL_START), color="#666666", linestyle="--", linewidth=1.1)
        ax.axvspan(pd.Timestamp(VAL_START), pd.Timestamp(VAL_END), color="#f1faee", alpha=0.5)

        per_model_rmsle = {}
        for m_key, (col, ls, lw, lbl) in style_map.items():
            ax.plot(
                e_sub["date"],
                e_sub[m_key],
                color=col,
                linestyle=ls,
                linewidth=lw,
                label=lbl,
                alpha=0.92,
                zorder=4,
            )
            per_model_rmsle[m_key] = compute_rmsle(
                e_sub["sales"].to_numpy(), np.log1p(e_sub[m_key].to_numpy())
            )

        series_metrics.append(
            {"store_nbr": s_nbr, "family": fam, "rmsle_by_model": per_model_rmsle}
        )
        ax.set_title(
            f"{title_cn}（LGBM RMSLE={per_model_rmsle['LightGBM']:.4f}）",
            fontweight="bold",
            fontsize=11.5,
        )
        ax.set_xlabel("日期")
        ax.set_ylabel("日销量（件）")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, ncol=2)

    fig.suptitle(
        "典型门店与核心品类预测曲线 vs 真实销量对比（阴影区为 16 天验证窗口）",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    out_path = FIGURES_DIR / "fig3_prediction_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path, series_metrics


def _plot_lgbm_importance(
    lgbm_model: lgb.LGBMRegressor, feature_cols: list[str]
) -> tuple[Path, list[dict]]:
    """Save Figure 4: LightGBM Top-15 Feature Importance by gain."""
    booster = lgbm_model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    total_gain = float(gain.sum()) if gain.sum() > 0 else 1.0

    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_gain": gain.astype(float),
                "importance_split": split.astype(int),
                "importance_gain_pct": (gain / total_gain * 100.0).astype(float),
            }
        )
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )
    top15 = imp_df.head(15).copy()

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    plot_df = top15.iloc[::-1]
    colors = sns.color_palette("viridis", n_colors=len(plot_df))
    bars = ax.barh(
        plot_df["feature"],
        plot_df["importance_gain_pct"],
        color=colors,
        edgecolor="#222222",
        linewidth=0.5,
    )
    for bar, pct, sp in zip(bars, plot_df["importance_gain_pct"], plot_df["importance_split"]):
        ax.text(
            pct + max(plot_df["importance_gain_pct"]) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}% (splits={sp})",
            va="center",
            fontsize=9,
        )

    ax.set_title(
        "LightGBM Top-15 特征重要性排序（按信息增益 Gain 占比）",
        fontweight="bold",
        fontsize=13,
    )
    ax.set_xlabel("信息增益占比 (%)")
    ax.set_ylabel("特征名称")
    ax.set_xlim(0, max(plot_df["importance_gain_pct"]) * 1.25)

    out_path = FIGURES_DIR / "fig4_lgbm_feature_importance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path, top15.to_dict(orient="records")


def run_train_eval() -> dict:
    """Run full training and validation pipeline across the 4 models."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    gpu_info = select_lowest_load_gpu()
    print(
        f"[TrainEval] Selected compute device: GPU {gpu_info['index']} "
        f"({gpu_info['name']}, free={gpu_info['free_mb']} MiB, util={gpu_info['util_pct']}%)"
    )

    train_feat_df, _, metadata = build_features()
    feature_cols = metadata["feature_cols"]
    cat_cols = metadata["cat_cols"]
    num_cols = metadata["num_cols"]

    val_mask = (train_feat_df["date"] >= pd.Timestamp(VAL_START)) & (
        train_feat_df["date"] <= pd.Timestamp(VAL_END)
    )
    tr_df = train_feat_df.loc[~val_mask].reset_index(drop=True)
    val_df = train_feat_df.loc[val_mask].reset_index(drop=True)
    y_val_sales = val_df["sales"].to_numpy(dtype=np.float64)

    print(f"[TrainEval] Split: train={len(tr_df):,} rows, val={len(val_df):,} rows ({VAL_START} ~ {VAL_END})")

    results = []
    preds_map = {}

    # 1. Ridge Regression
    print("[1/4] Training Ridge Regression...")
    pred_ridge, t_ridge, inf_ridge, info_ridge = train_predict_ridge(tr_df, val_df, num_cols, cat_cols)
    m_ridge = eval_predictions(y_val_sales, pred_ridge)
    preds_map["Ridge"] = pred_ridge
    results.append(
        {
            "model_key": "Ridge",
            "display_name": "Ridge 线性基线",
            "val_rmsle": m_ridge["rmsle"],
            "val_mae_sales": m_ridge["mae_sales"],
            "val_rmse_sales": m_ridge["rmse_sales"],
            "train_time_sec": round(t_ridge, 3),
            "infer_time_sec": round(inf_ridge, 4),
            "hyperparameters": info_ridge,
        }
    )
    print(f"  -> Ridge RMSLE={m_ridge['rmsle']:.5f} | train={t_ridge:.2f}s")

    # 2. Random Forest
    print("[2/4] Training Random Forest Regressor...")
    pred_rf, t_rf, inf_rf, info_rf = train_predict_rf(tr_df, val_df, feature_cols)
    m_rf = eval_predictions(y_val_sales, pred_rf)
    preds_map["RandomForest"] = pred_rf
    results.append(
        {
            "model_key": "RandomForest",
            "display_name": "Random Forest",
            "val_rmsle": m_rf["rmsle"],
            "val_mae_sales": m_rf["mae_sales"],
            "val_rmse_sales": m_rf["rmse_sales"],
            "train_time_sec": round(t_rf, 3),
            "infer_time_sec": round(inf_rf, 4),
            "hyperparameters": info_rf,
        }
    )
    print(f"  -> Random Forest RMSLE={m_rf['rmsle']:.5f} | train={t_rf:.2f}s")

    # 3. LightGBM
    print("[3/4] Training LightGBM Regressor...")
    lgbm_model, pred_lgbm, t_lgbm, inf_lgbm, info_lgbm = train_predict_lgbm(
        tr_df, val_df, feature_cols, cat_cols
    )
    m_lgbm = eval_predictions(y_val_sales, pred_lgbm)
    preds_map["LightGBM"] = pred_lgbm
    results.append(
        {
            "model_key": "LightGBM",
            "display_name": "LightGBM",
            "val_rmsle": m_lgbm["rmsle"],
            "val_mae_sales": m_lgbm["mae_sales"],
            "val_rmse_sales": m_lgbm["rmse_sales"],
            "train_time_sec": round(t_lgbm, 3),
            "infer_time_sec": round(inf_lgbm, 4),
            "hyperparameters": info_lgbm,
        }
    )
    print(f"  -> LightGBM RMSLE={m_lgbm['rmsle']:.5f} (best_iter={info_lgbm['best_iteration']}) | train={t_lgbm:.2f}s")

    # 4. PyTorch 1D-CNN + Entity Embedding
    print("[4/4] Training PyTorch TemporalCNNNet...")
    pred_cnn, t_cnn, inf_cnn, info_cnn = train_predict_torch(
        tr_df, val_df, metadata, gpu_info
    )
    m_cnn = eval_predictions(y_val_sales, pred_cnn)
    preds_map["PyTorch_1DCNN"] = pred_cnn
    results.append(
        {
            "model_key": "PyTorch_1DCNN",
            "display_name": "PyTorch 1D-CNN",
            "val_rmsle": m_cnn["rmsle"],
            "val_mae_sales": m_cnn["mae_sales"],
            "val_rmse_sales": m_cnn["rmse_sales"],
            "train_time_sec": round(t_cnn, 3),
            "infer_time_sec": round(inf_cnn, 4),
            "hyperparameters": info_cnn,
        }
    )
    print(
        f"  -> PyTorch 1D-CNN RMSLE={m_cnn['rmsle']:.5f} "
        f"(best_epoch={info_cnn['best_epoch']}, vram={info_cnn['peak_vram_mb']} MiB) | train={t_cnn:.2f}s"
    )

    best_entry = min(results, key=lambda r: r["val_rmsle"])
    print(f"[TrainEval] Best model: {best_entry['model_key']} (RMSLE={best_entry['val_rmsle']:.5f})")

    # Generate Figures 2, 3, 4
    fig2_path = _plot_model_comparison(results)
    fig3_path, series_metrics = _plot_prediction_curves(train_feat_df, val_df, preds_map)
    fig4_path, top15_features = _plot_lgbm_importance(lgbm_model, feature_cols)

    metrics_payload = {
        "split": {
            "train_start": str(tr_df["date"].min().date()),
            "train_end": str(tr_df["date"].max().date()),
            "train_rows": int(len(tr_df)),
            "val_start": VAL_START,
            "val_end": VAL_END,
            "val_rows": int(len(val_df)),
            "num_features": len(feature_cols),
        },
        "gpu_selected": gpu_info,
        "best_model": best_entry["model_key"],
        "best_val_rmsle": best_entry["val_rmsle"],
        "models": results,
        "top15_features": top15_features,
        "sample_series_metrics": series_metrics,
        "figures": {
            "fig2_model_comparison": str(fig2_path),
            "fig3_prediction_curves": str(fig3_path),
            "fig4_lgbm_feature_importance": str(fig4_path),
        },
    }

    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    print(f"[TrainEval] Saved metrics to {metrics_path}")
    print(f"[TrainEval] Saved figures: {fig2_path.name}, {fig3_path.name}, {fig4_path.name}")
    return metrics_payload


if __name__ == "__main__":
    run_train_eval()
