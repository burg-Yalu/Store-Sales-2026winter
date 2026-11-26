"""Exploratory Data Analysis (EDA) for Kaggle Store Sales - Time Series Forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"


def configure_matplotlib() -> None:
    """Configure matplotlib with CJK font support and clean publication style."""
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for font_path in font_candidates:
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    # NotoSansCJK-Regular.ttc registers under "Noto Sans CJK JP" which covers SC/TC/JP + ASCII
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "Noto Serif CJK JP",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def run_eda() -> dict:
    """Load competition CSV files, compute EDA statistics, and save Figure 1."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("[EDA] Loading datasets...")
    train = pd.read_csv(
        DATA_DIR / "train.csv",
        parse_dates=["date"],
        dtype={
            "id": "int32",
            "store_nbr": "int16",
            "family": "category",
            "sales": "float32",
            "onpromotion": "int32",
        },
    )
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(DATA_DIR / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["date"])

    # 1. Daily total sales trend
    daily_sales = (
        train.groupby("date", as_index=False)
        .agg(total_sales=("sales", "sum"), total_promo=("onpromotion", "sum"))
        .sort_values("date")
    )
    daily_sales["rolling_30d"] = daily_sales["total_sales"].rolling(30, min_periods=1).mean()
    daily_sales["dayofweek"] = daily_sales["date"].dt.dayofweek
    daily_sales["month"] = daily_sales["date"].dt.month
    daily_sales["year"] = daily_sales["date"].dt.year

    # 2. Weekday & Monthly seasonality
    dow_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    dow_stats = (
        daily_sales.groupby("dayofweek", as_index=False)["total_sales"]
        .agg(["mean", "std"])
        .reset_index()
    )
    dow_stats["day_name"] = [dow_names[i] for i in dow_stats["dayofweek"]]

    month_stats = (
        daily_sales.groupby("month", as_index=False)["total_sales"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # 3. Promotion impact on non-zero/all log1p(sales)
    promo_mask = train["onpromotion"] > 0
    promo_stats = {
        "promo_ratio": float(promo_mask.mean()),
        "mean_sales_promo": float(train.loc[promo_mask, "sales"].mean()),
        "mean_sales_no_promo": float(train.loc[~promo_mask, "sales"].mean()),
        "median_sales_promo": float(train.loc[promo_mask, "sales"].median()),
        "median_sales_no_promo": float(train.loc[~promo_mask, "sales"].median()),
        "mean_log1p_promo": float(np.log1p(train.loc[promo_mask, "sales"]).mean()),
        "mean_log1p_no_promo": float(np.log1p(train.loc[~promo_mask, "sales"]).mean()),
    }

    # Sample for smooth KDE/violin plot (fast & memory-light)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(train), size=min(200_000, len(train)), replace=False)
    sample_df = train.iloc[sample_idx][["sales", "onpromotion"]].copy()
    sample_df["log1p_sales"] = np.log1p(sample_df["sales"].astype("float64"))
    sample_df["促销状态"] = np.where(sample_df["onpromotion"] > 0, "有促销 (>0)", "无促销 (=0)")

    # 4. Holiday & Payday impact (focus on effective non-transferred holidays)
    eff_holidays = holidays.loc[~holidays["transferred"]].copy()
    # Priority: National > Regional > Local > Event > Work Day
    holiday_day_type = (
        eff_holidays.groupby("date")["locale"]
        .first()
        .reindex(daily_sales["date"])
        .fillna("普通日")
    )
    daily_sales["day_category"] = holiday_day_type.values
    # Distinguish Work Day explicitly if present
    work_days = set(eff_holidays.loc[eff_holidays["type"] == "Work Day", "date"])
    daily_sales.loc[daily_sales["date"].isin(work_days), "day_category"] = "调休工作日"

    cat_map = {
        "普通日": "普通日",
        "National": "国家级节假日",
        "Regional": "省级节假日",
        "Local": "地方级节假日",
        "调休工作日": "调休工作日",
    }
    daily_sales["day_category_cn"] = daily_sales["day_category"].map(cat_map).fillna("其他")
    holiday_stats = (
        daily_sales.groupby("day_category_cn", as_index=False)["total_sales"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    # Payday effect (15th and last day of month in Ecuador public sector)
    is_payday = (daily_sales["date"].dt.day == 15) | (daily_sales["date"].dt.is_month_end)
    payday_mean = float(daily_sales.loc[is_payday, "total_sales"].mean())
    non_payday_mean = float(daily_sales.loc[~is_payday, "total_sales"].mean())

    # 5. Top-10 product families by total sales
    family_stats = (
        train.groupby("family", observed=True)["sales"]
        .agg(
            total_sales="sum",
            mean_sales="mean",
            zero_rate=lambda s: float((s == 0).mean()),
        )
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )
    top10_families = family_stats.head(10).copy()

    # 6. Store type stats
    train_store = daily_sales_store = (
        train.groupby(["store_nbr"], as_index=False)["sales"].mean().merge(stores, on="store_nbr")
    )
    store_type_stats = (
        train_store.groupby("type", as_index=False)["sales"]
        .agg(["count", "mean"])
        .reset_index()
    )

    # 7. Oil correlation with daily sales (2013-2017)
    oil_clean = oil.copy()
    oil_clean["dcoilwtico"] = oil_clean["dcoilwtico"].interpolate().bfill().ffill()
    merged_oil = daily_sales.merge(oil_clean, on="date", how="left")
    oil_corr = float(merged_oil["total_sales"].corr(merged_oil["dcoilwtico"]))

    # Plot Figure 1: 3x2 grid (300 dpi)
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 13.5))
    plt.subplots_adjust(hspace=0.38, wspace=0.34)

    # (a) Daily total sales trend
    ax = axes[0, 0]
    ax.plot(
        daily_sales["date"],
        daily_sales["total_sales"] / 1e3,
        color="#7f9eb2",
        alpha=0.55,
        linewidth=0.8,
        label="日总销量",
    )
    ax.plot(
        daily_sales["date"],
        daily_sales["rolling_30d"] / 1e3,
        color="#1f4e78",
        linewidth=2.0,
        label="30日滑动平均",
    )
    ax.axvline(pd.Timestamp("2016-04-16"), color="#d9534f", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(
        pd.Timestamp("2016-04-25"),
        daily_sales["total_sales"].max() / 1e3 * 0.90,
        "2016-04 厄瓜多尔地震",
        color="#d9534f",
        fontsize=9,
    )
    ax.set_title("(a) 2013–2017 每日总销量时序趋势", fontweight="bold", fontsize=12)
    ax.set_xlabel("日期")
    ax.set_ylabel("全店总销量（千件）")
    ax.legend(loc="upper left", frameon=True)

    # (b) Day of week seasonality
    ax = axes[0, 1]
    palette_dow = ["#4a7c59" if i < 5 else "#e07a5f" for i in range(7)]
    bars = ax.bar(
        dow_stats["day_name"],
        dow_stats["mean"] / 1e3,
        color=palette_dow,
        edgecolor="#333333",
        linewidth=0.6,
        alpha=0.9,
    )
    for bar, val in zip(bars, dow_stats["mean"] / 1e3):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 10, f"{val:.0f}k", ha="center", va="bottom", fontsize=9)
    ax.set_title("(b) 星期周期性分布（周末消费高峰）", fontweight="bold", fontsize=12)
    ax.set_xlabel("星期")
    ax.set_ylabel("日均总销量（千件）")
    ax.set_ylim(0, dow_stats["mean"].max() / 1e3 * 1.15)

    # (c) Monthly seasonality
    ax = axes[1, 0]
    month_colors = ["#e07a5f" if m == 12 else "#3d5a80" for m in month_stats["month"]]
    bars_m = ax.bar(
        [f"{m}月" for m in month_stats["month"]],
        month_stats["mean"] / 1e3,
        color=month_colors,
        edgecolor="#333333",
        linewidth=0.6,
        alpha=0.9,
    )
    for bar, val in zip(bars_m, month_stats["mean"] / 1e3):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 8, f"{val:.0f}k", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("(c) 月份季节性分布（12月年末大促峰值）", fontweight="bold", fontsize=12)
    ax.set_xlabel("月份")
    ax.set_ylabel("日均总销量（千件）")
    ax.set_ylim(0, month_stats["mean"].max() / 1e3 * 1.15)

    # (d) Promotion impact
    ax = axes[1, 1]
    sns.boxplot(
        data=sample_df,
        x="促销状态",
        y="log1p_sales",
        hue="促销状态",
        palette={"无促销 (=0)": "#8d99ae", "有促销 (>0)": "#ef476f"},
        legend=False,
        width=0.5,
        fliersize=1.5,
        ax=ax,
    )
    ax.set_title("(d) 促销对商品对数销量 log1p(sales) 的影响", fontweight="bold", fontsize=12)
    ax.set_xlabel("是否处于促销状态")
    ax.set_ylabel("log1p(sales)")
    ax.text(
        0.03,
        0.92,
        f"有促销均值: {promo_stats['mean_sales_promo']:.1f} (log1p={promo_stats['mean_log1p_promo']:.2f})\n"
        f"无促销均值: {promo_stats['mean_sales_no_promo']:.1f} (log1p={promo_stats['mean_log1p_no_promo']:.2f})",
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
    )

    # (e) Holiday & Payday impact
    ax = axes[2, 0]
    hol_plot = holiday_stats.copy()
    bars_h = ax.bar(
        hol_plot["day_category_cn"],
        hol_plot["mean"] / 1e3,
        color=["#2a9d8f", "#264653", "#e9c46a", "#f4a261", "#e76f51"][: len(hol_plot)],
        edgecolor="#333333",
        linewidth=0.6,
        alpha=0.9,
    )
    for bar, val, cnt in zip(bars_h, hol_plot["mean"] / 1e3, hol_plot["count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val:.0f}k\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_title(
        f"(e) 不同节假日类型日均销量对比（发薪日均值={payday_mean/1e3:.0f}k vs 非发薪日={non_payday_mean/1e3:.0f}k）",
        fontweight="bold",
        fontsize=11,
    )
    ax.set_xlabel("日期类型")
    ax.set_ylabel("日均总销量（千件）")
    ax.set_ylim(0, hol_plot["mean"].max() / 1e3 * 1.22)

    # (f) Top-10 product families
    ax = axes[2, 1]
    top10_plot = top10_families.sort_values("total_sales", ascending=True)
    ax.barh(
        top10_plot["family"].astype(str),
        top10_plot["total_sales"] / 1e6,
        color="#457b9d",
        edgecolor="#222222",
        linewidth=0.5,
        alpha=0.9,
    )
    for idx, (_, row) in enumerate(top10_plot.iterrows()):
        ax.text(
            row["total_sales"] / 1e6 + 3,
            idx,
            f"{row['total_sales']/1e6:.1f}M",
            va="center",
            fontsize=8.5,
        )
    ax.set_title("(f) Top-10 核心商品族（Family）累计总销量", fontweight="bold", fontsize=12)
    ax.set_xlabel("累计销量（百万件）")
    ax.set_ylabel("商品族")
    ax.set_xlim(0, top10_plot["total_sales"].max() / 1e6 * 1.18)

    fig.suptitle(
        "Kaggle Store Sales 探索性数据分析：时间趋势、周期性与外部冲击",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig_path = FIGURES_DIR / "fig1_eda_sales_trends.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "num_stores": int(train["store_nbr"].nunique()),
        "num_families": int(train["family"].nunique()),
        "train_date_min": str(train["date"].min().date()),
        "train_date_max": str(train["date"].max().date()),
        "test_date_min": str(test["date"].min().date()),
        "test_date_max": str(test["date"].max().date()),
        "zero_sales_ratio": float((train["sales"] == 0).mean()),
        "mean_sales": float(train["sales"].mean()),
        "max_sales": float(train["sales"].max()),
        "oil_missing_count": int(oil["dcoilwtico"].isna().sum()),
        "oil_sales_pearson_corr": oil_corr,
        "daily_total_sales_mean": float(daily_sales["total_sales"].mean()),
        "daily_total_sales_min": float(daily_sales["total_sales"].min()),
        "daily_total_sales_max": float(daily_sales["total_sales"].max()),
        "payday_daily_mean": payday_mean,
        "non_payday_daily_mean": non_payday_mean,
        "promotion_stats": promo_stats,
        "weekday_daily_mean": {
            row["day_name"]: float(row["mean"]) for _, row in dow_stats.iterrows()
        },
        "month_daily_mean": {
            int(row["month"]): float(row["mean"]) for _, row in month_stats.iterrows()
        },
        "holiday_daily_mean": {
            row["day_category_cn"]: {"count": int(row["count"]), "mean": float(row["mean"])}
            for _, row in holiday_stats.iterrows()
        },
        "top10_families": [
            {
                "family": str(row["family"]),
                "total_sales": float(row["total_sales"]),
                "mean_sales": float(row["mean_sales"]),
                "zero_rate": float(row["zero_rate"]),
            }
            for _, row in top10_families.iterrows()
        ],
        "store_type_mean_sales": {
            str(row["type"]): {"count": int(row["count"]), "mean_sales": float(row["mean"])}
            for _, row in store_type_stats.iterrows()
        },
        "figure_path": str(fig_path),
    }

    summary_path = OUTPUT_DIR / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[EDA] Saved figure to {fig_path}")
    print(f"[EDA] Saved summary to {summary_path}")
    return summary


if __name__ == "__main__":
    run_eda()
