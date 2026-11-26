"""Time-series feature engineering for Kaggle Store Sales forecasting.

All sales- and transaction-derived lag/rolling features use a minimum lag of
16 days (matching the 16-day test forecast horizon) on a complete daily calendar
matrix so there is zero data leakage and no off-by-one shift around Dec 25.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"

HORIZON_DAYS = 16
# Consecutive 14-day window ending at t-16 (chronological: lag_29 .. lag_16)
SEQ_LAGS = list(range(29, 15, -1))
EXTRA_LAGS = [35, 42, 49, 56, 364]
ALL_SALES_LAGS = SEQ_LAGS + EXTRA_LAGS


def _build_oil_features(full_dates: pd.DatetimeIndex) -> pd.DataFrame:
    oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
    oil_df = pd.DataFrame({"date": full_dates}).merge(oil, on="date", how="left")
    oil_df["dcoilwtico"] = oil_df["dcoilwtico"].interpolate(method="linear").bfill().ffill()
    oil_df["oil_price"] = oil_df["dcoilwtico"].astype("float32")
    oil_df["oil_roll_mean_7"] = oil_df["oil_price"].rolling(7, min_periods=1).mean().astype("float32")
    oil_df["oil_roll_mean_28"] = oil_df["oil_price"].rolling(28, min_periods=1).mean().astype("float32")
    oil_df["oil_diff_7"] = (oil_df["oil_price"] - oil_df["oil_roll_mean_7"]).astype("float32")
    oil_df["oil_diff_28"] = (oil_df["oil_price"] - oil_df["oil_roll_mean_28"]).astype("float32")
    return oil_df.drop(columns=["dcoilwtico"])


def _build_calendar_features(full_dates: pd.DatetimeIndex) -> pd.DataFrame:
    cal = pd.DataFrame({"date": full_dates})
    cal["dayofweek"] = cal["date"].dt.dayofweek.astype("int8")
    cal["is_weekend"] = (cal["dayofweek"] >= 5).astype("int8")
    cal["day"] = cal["date"].dt.day.astype("int8")
    cal["month"] = cal["date"].dt.month.astype("int8")
    cal["dayofyear"] = cal["date"].dt.dayofyear.astype("int16")
    cal["weekofyear"] = cal["date"].dt.isocalendar().week.astype("int16")

    # Cyclical encodings
    cal["dow_sin"] = np.sin(2 * np.pi * cal["dayofweek"] / 7.0).astype("float32")
    cal["dow_cos"] = np.cos(2 * np.pi * cal["dayofweek"] / 7.0).astype("float32")
    cal["month_sin"] = np.sin(2 * np.pi * (cal["month"] - 1) / 12.0).astype("float32")
    cal["month_cos"] = np.cos(2 * np.pi * (cal["month"] - 1) / 12.0).astype("float32")
    cal["doy_sin"] = np.sin(2 * np.pi * cal["dayofyear"] / 365.25).astype("float32")
    cal["doy_cos"] = np.cos(2 * np.pi * cal["dayofyear"] / 365.25).astype("float32")

    # Ecuador public-sector payday: 15th and last day of month
    cal["is_payday"] = ((cal["day"] == 15) | cal["date"].dt.is_month_end).astype("int8")
    cal["is_new_year"] = ((cal["month"] == 1) & (cal["day"] == 1)).astype("int8")
    cal["days_since_start"] = (
        (cal["date"] - full_dates.min()).dt.days / float(len(full_dates))
    ).astype("float32")
    cal["is_earthquake_period"] = (
        (cal["date"] >= pd.Timestamp("2016-04-16")) & (cal["date"] <= pd.Timestamp("2016-05-15"))
    ).astype("int8")
    return cal


def _build_holiday_features(full_dates: pd.DatetimeIndex, stores: pd.DataFrame) -> pd.DataFrame:
    """Create store-date level holiday flags respecting transferred & locale rules."""
    holidays = pd.read_csv(DATA_DIR / "holidays_events.csv", parse_dates=["date"])
    eff = holidays.loc[~holidays["transferred"]].copy()

    # National holidays & Work Days
    nat_dates = set(eff.loc[(eff["locale"] == "National") & (eff["type"] != "Work Day"), "date"])
    work_dates = set(eff.loc[eff["type"] == "Work Day", "date"])
    nat_eve_dates = {d - pd.Timedelta(days=1) for d in nat_dates}
    nat_after_dates = {d + pd.Timedelta(days=1) for d in nat_dates}

    # Regional holidays (state -> set of dates)
    reg_df = eff.loc[eff["locale"] == "Regional", ["date", "locale_name"]]
    reg_map = reg_df.groupby("locale_name")["date"].apply(set).to_dict()

    # Local holidays (city -> set of dates)
    loc_df = eff.loc[eff["locale"] == "Local", ["date", "locale_name"]]
    loc_map = loc_df.groupby("locale_name")["date"].apply(set).to_dict()

    records = []
    date_list = list(full_dates)
    for _, srow in stores.iterrows():
        s_nbr = int(srow["store_nbr"])
        s_reg_dates = reg_map.get(srow["state"], set())
        s_loc_dates = loc_map.get(srow["city"], set())
        for d in date_list:
            is_nat = 1 if d in nat_dates else 0
            is_reg = 1 if d in s_reg_dates else 0
            is_loc = 1 if d in s_loc_dates else 0
            is_wrk = 1 if d in work_dates else 0
            is_any = 1 if (is_nat or is_reg or is_loc) else 0
            records.append(
                (
                    d,
                    s_nbr,
                    is_nat,
                    is_reg,
                    is_loc,
                    is_wrk,
                    is_any,
                    1 if d in nat_eve_dates else 0,
                    1 if d in nat_after_dates else 0,
                )
            )
    hol_df = pd.DataFrame(
        records,
        columns=[
            "date",
            "store_nbr",
            "is_national_holiday",
            "is_regional_holiday",
            "is_local_holiday",
            "is_work_day",
            "is_any_holiday",
            "is_national_holiday_eve",
            "is_national_holiday_after",
        ],
    )
    for col in hol_df.columns[2:]:
        hol_df[col] = hol_df[col].astype("int8")
    hol_df["store_nbr"] = hol_df["store_nbr"].astype("int16")
    return hol_df


def build_features(
    start_date: str = "2015-01-01",
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build engineered features for train (from start_date) and test sets.

    Returns:
        train_feat_df: DataFrame containing features + target (`sales`, `log1p_sales`)
        test_feat_df: DataFrame containing features + `id` for Kaggle test.csv
        metadata: dict with feature column lists and categorical mappings
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_cache = CACHE_DIR / "train_features.pkl"
    test_cache = CACHE_DIR / "test_features.pkl"
    meta_cache = CACHE_DIR / "feature_meta.json"

    if not force_rebuild and train_cache.exists() and test_cache.exists() and meta_cache.exists():
        print("[Features] Loading cached features from outputs/cache/...")
        train_feat_df = pd.read_pickle(train_cache)
        test_feat_df = pd.read_pickle(test_cache)
        with open(meta_cache, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return train_feat_df, test_feat_df, metadata

    t0 = time.perf_counter()
    print("[Features] Reading raw CSV files...")
    train = pd.read_csv(
        DATA_DIR / "train.csv",
        parse_dates=["date"],
        dtype={
            "id": "int32",
            "store_nbr": "int16",
            "family": "str",
            "sales": "float32",
            "onpromotion": "int32",
        },
    )
    test = pd.read_csv(
        DATA_DIR / "test.csv",
        parse_dates=["date"],
        dtype={
            "id": "int32",
            "store_nbr": "int16",
            "family": "str",
            "onpromotion": "int32",
        },
    )
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["date"])

    min_date = train["date"].min()
    max_date = test["date"].max()
    full_dates = pd.date_range(min_date, max_date, freq="D")

    # Sort unique (store_nbr, family) pairs
    train["is_test"] = False
    test["is_test"] = True
    test["sales"] = np.nan

    combined = pd.concat([train, test], ignore_index=True)
    combined["log1p_sales"] = np.log1p(combined["sales"]).astype("float32")

    # Pivot to (num_dates, 1782) for fast calendar-exact lag & rolling computations
    print("[Features] Building calendar-aligned lag & rolling sales matrices...")
    sales_mat = (
        combined.pivot(index="date", columns=["store_nbr", "family"], values="log1p_sales")
        .reindex(full_dates)
    )
    # Only fill Dec 25 (closed Christmas days inside train window) with 0.0, keep test NaN
    train_end = train["date"].max()
    train_mask_cal = sales_mat.index <= train_end
    sales_mat.loc[train_mask_cal] = sales_mat.loc[train_mask_cal].fillna(0.0)
    sales_mat = sales_mat.astype("float32")

    promo_mat = (
        combined.pivot(index="date", columns=["store_nbr", "family"], values="onpromotion")
        .reindex(full_dates)
        .fillna(0.0)
        .astype("float32")
    )

    zero_mat = (sales_mat == 0.0).astype("float32")
    zero_mat.loc[~train_mask_cal] = np.nan

    # Select only dates >= start_date for final dataset (keeps lag_364 populated!)
    keep_dates = full_dates[full_dates >= pd.Timestamp(start_date)]

    def _stack_series(mat: pd.DataFrame, col_name: str) -> pd.Series:
        sub = mat.loc[keep_dates]
        s = sub.stack(["store_nbr", "family"], future_stack=True)
        s.name = col_name
        return s.astype("float32")

    feat_series_list = []

    # 1. Sales lags (all >= 16 days)
    for lag in ALL_SALES_LAGS:
        feat_series_list.append(_stack_series(sales_mat.shift(lag), f"sales_lag_{lag}"))

    # 2. Rolling stats on shift(16)
    s16 = sales_mat.shift(HORIZON_DAYS)
    for win in [7, 14, 28, 60]:
        feat_series_list.append(
            _stack_series(s16.rolling(win, min_periods=1).mean(), f"sales_roll_mean_{win}_s16")
        )
        if win in (7, 14, 28):
            feat_series_list.append(
                _stack_series(
                    s16.rolling(win, min_periods=2).std().fillna(0.0),
                    f"sales_roll_std_{win}_s16",
                )
            )

    # EWM on shift(16)
    feat_series_list.append(
        _stack_series(s16.ewm(span=14, min_periods=1).mean(), "sales_ewm_14_s16")
    )

    # Same-weekday 4-week average (>=16d: lags 21, 28, 35, 42)
    same_dow_4w = (
        sales_mat.shift(21) + sales_mat.shift(28) + sales_mat.shift(35) + sales_mat.shift(42)
    ) / 4.0
    feat_series_list.append(_stack_series(same_dow_4w, "sales_same_dow_mean_4w"))

    # Zero rate over last 28 days shifted by 16
    feat_series_list.append(
        _stack_series(
            zero_mat.shift(HORIZON_DAYS).rolling(28, min_periods=1).mean(),
            "zero_rate_28_s16",
        )
    )

    # 3. Promotion features (known for all train & test dates, plus 14d historical sequence)
    log_promo_mat = np.log1p(promo_mat).astype("float32")
    feat_series_list.append(_stack_series(promo_mat, "onpromotion"))
    feat_series_list.append(_stack_series(log_promo_mat, "log1p_onpromotion"))
    feat_series_list.append(_stack_series(promo_mat.shift(1).fillna(0.0), "promo_lag_1"))
    feat_series_list.append(_stack_series(promo_mat.shift(7).fillna(0.0), "promo_lag_7"))
    feat_series_list.append(
        _stack_series(promo_mat.rolling(7, min_periods=1).mean(), "promo_roll_mean_7")
    )
    feat_series_list.append(
        _stack_series(promo_mat.rolling(28, min_periods=1).mean(), "promo_roll_mean_28")
    )
    # 14-day promotion lags aligned with SEQ_LAGS for 1D-CNN 2nd channel
    for lag in SEQ_LAGS:
        feat_series_list.append(_stack_series(log_promo_mat.shift(lag).fillna(0.0), f"promo_lag_{lag}"))

    print("[Features] Concatenating stacked matrix features...")
    panel_df = pd.concat(feat_series_list, axis=1).reset_index()
    panel_df = panel_df.rename(columns={"level_0": "date"})
    panel_df["store_nbr"] = panel_df["store_nbr"].astype("int16")

    # Derived trend & promotion relative ratio
    panel_df["sales_trend_7_28"] = (
        panel_df["sales_roll_mean_7_s16"] - panel_df["sales_roll_mean_28_s16"]
    ).astype("float32")
    panel_df["promo_rel_28"] = (
        panel_df["log1p_onpromotion"] - np.log1p(panel_df["promo_roll_mean_28"])
    ).astype("float32")

    # 4. Store transactions features (lagged >= 16 days)
    print("[Features] Merging transactions, calendar, oil, holidays, and store metadata...")
    trans_mat = (
        transactions.pivot(index="date", columns="store_nbr", values="transactions")
        .reindex(full_dates)
        .astype("float32")
    )
    trans_mat.loc[train_mask_cal] = trans_mat.loc[train_mask_cal].fillna(0.0)
    log_trans = np.log1p(trans_mat).astype("float32")
    t16 = log_trans.shift(HORIZON_DAYS)
    trans_feats = pd.concat(
        [
            t16.loc[keep_dates].stack(future_stack=True).rename("trans_lag_16"),
            t16.rolling(7, min_periods=1).mean().loc[keep_dates].stack(future_stack=True).rename("trans_roll_mean_7_s16"),
            t16.rolling(28, min_periods=1).mean().loc[keep_dates].stack(future_stack=True).rename("trans_roll_mean_28_s16"),
        ],
        axis=1,
    ).reset_index()
    trans_feats = trans_feats.rename(columns={"level_0": "date"})
    trans_feats["store_nbr"] = trans_feats["store_nbr"].astype("int16")
    panel_df = panel_df.merge(trans_feats, on=["date", "store_nbr"], how="left")

    # 5. Calendar + Oil + Holidays + Stores
    cal_df = _build_calendar_features(keep_dates)
    oil_df = _build_oil_features(full_dates)
    oil_df = oil_df.loc[oil_df["date"].isin(keep_dates)].copy()
    hol_df = _build_holiday_features(keep_dates, stores)

    panel_df = panel_df.merge(cal_df, on="date", how="left")
    panel_df = panel_df.merge(oil_df, on="date", how="left")
    panel_df = panel_df.merge(hol_df, on=["date", "store_nbr"], how="left")
    panel_df = panel_df.merge(stores, on="store_nbr", how="left")

    # 6. Encode categorical metadata cleanly to integer IDs
    cat_mappings = {}
    cat_cols = []
    for raw_col, id_col in [
        ("store_nbr", "store_nbr_id"),
        ("family", "family_id"),
        ("city", "city_id"),
        ("state", "state_id"),
        ("type", "store_type_id"),
        ("cluster", "cluster_id"),
    ]:
        cats = sorted(panel_df[raw_col].unique().tolist())
        mapping = {v: idx for idx, v in enumerate(cats)}
        panel_df[id_col] = panel_df[raw_col].map(mapping).astype("int16")
        cat_mappings[id_col] = {str(k): int(v) for k, v in mapping.items()}
        cat_cols.append(id_col)

    # Merge back original id, sales, is_test (so Dec 25 missing rows in train are excluded)
    base_keys = combined.loc[
        combined["date"] >= pd.Timestamp(start_date),
        ["id", "date", "store_nbr", "family", "sales", "log1p_sales", "is_test"],
    ]
    final_df = base_keys.merge(panel_df, on=["date", "store_nbr", "family"], how="left")

    # Fill any edge NaNs in numeric lag/trans cols with 0.0
    exclude_cols = {
        "id",
        "date",
        "store_nbr",
        "family",
        "sales",
        "log1p_sales",
        "is_test",
        "city",
        "state",
        "type",
        "cluster",
    }
    feature_cols = [c for c in final_df.columns if c not in exclude_cols]
    for c in feature_cols:
        if final_df[c].isna().any():
            final_df[c] = final_df[c].fillna(0.0)

    train_feat_df = final_df.loc[~final_df["is_test"]].drop(columns=["is_test"]).reset_index(drop=True)
    test_feat_df = (
        final_df.loc[final_df["is_test"]]
        .drop(columns=["is_test", "sales", "log1p_sales"])
        .sort_values("id")
        .reset_index(drop=True)
    )

    seq_sales_cols = [f"sales_lag_{lag}" for lag in SEQ_LAGS]
    seq_promo_cols = [f"promo_lag_{lag}" for lag in SEQ_LAGS]

    metadata = {
        "start_date": start_date,
        "train_rows": int(len(train_feat_df)),
        "test_rows": int(len(test_feat_df)),
        "num_features": len(feature_cols),
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": [c for c in feature_cols if c not in cat_cols],
        "seq_sales_cols": seq_sales_cols,
        "seq_promo_cols": seq_promo_cols,
        "cat_cardinalities": {c: len(m) for c, m in cat_mappings.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    print(
        f"[Features] Done in {metadata['elapsed_sec']}s | "
        f"train={train_feat_df.shape}, test={test_feat_df.shape}, features={len(feature_cols)}"
    )
    train_feat_df.to_pickle(train_cache)
    test_feat_df.to_pickle(test_cache)
    with open(meta_cache, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return train_feat_df, test_feat_df, metadata


if __name__ == "__main__":
    build_features(force_rebuild=True)
