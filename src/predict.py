"""Generate final Kaggle submission using the best validation model."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features
from train_eval import (
    select_lowest_load_gpu,
    train_predict_lgbm,
    train_predict_rf,
    train_predict_ridge,
    train_predict_torch,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def generate_submission() -> dict:
    """Retrain the best model on full train data (up to 2017-08-15) and predict test.csv."""
    metrics_path = OUTPUT_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path} not found. Please run src/train_eval.py first."
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_model = metrics["best_model"]
    best_entry = next(m for m in metrics["models"] if m["model_key"] == best_model)
    print(f"[Predict] Best validation model: {best_model} (val RMSLE={best_entry['val_rmsle']:.5f})")

    train_feat_df, test_feat_df, metadata = build_features()
    feature_cols = metadata["feature_cols"]
    cat_cols = metadata["cat_cols"]
    num_cols = metadata["num_cols"]

    t0 = time.perf_counter()
    if best_model == "LightGBM":
        best_iter = int(best_entry["hyperparameters"].get("best_iteration", 1200))
        full_n_estimators = max(100, int(round(best_iter * 1.03)))
        print(f"[Predict] Retraining LightGBM on full {len(train_feat_df):,} rows (n_estimators={full_n_estimators})...")
        model, _, _, _, _ = train_predict_lgbm(
            train_feat_df,
            eval_df=None,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            n_estimators=full_n_estimators,
        )
        pred_log1p = model.predict(test_feat_df[feature_cols]).astype(np.float64)
    elif best_model == "PyTorch_1DCNN":
        gpu_info = select_lowest_load_gpu()
        best_epochs = int(best_entry["hyperparameters"].get("best_epoch", 12))
        print(f"[Predict] Retraining PyTorch_1DCNN on full {len(train_feat_df):,} rows (epochs={best_epochs})...")
        pred_log1p, _, _, _ = train_predict_torch(
            train_feat_df, test_feat_df, metadata, gpu_info, epochs=best_epochs, eval_has_labels=False
        )
    elif best_model == "RandomForest":
        print(f"[Predict] Retraining RandomForest on full {len(train_feat_df):,} rows...")
        pred_log1p, _, _, _ = train_predict_rf(train_feat_df, test_feat_df, feature_cols)
    else:
        print(f"[Predict] Retraining Ridge on full {len(train_feat_df):,} rows...")
        pred_log1p, _, _, _ = train_predict_ridge(train_feat_df, test_feat_df, num_cols, cat_cols)

    elapsed = time.perf_counter() - t0
    pred_sales = np.maximum(0.0, np.expm1(pred_log1p))

    submission = pd.DataFrame(
        {
            "id": test_feat_df["id"].astype(int),
            "sales": np.round(pred_sales, 4),
        }
    ).sort_values("id").reset_index(drop=True)

    # Strict validation against sample_submission.csv
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    assert list(submission.columns) == ["id", "sales"], "Invalid submission columns"
    assert len(submission) == len(sample_sub), f"Row count mismatch: {len(submission)} vs {len(sample_sub)}"
    assert (submission["id"].values == sample_sub["id"].values).all(), "ID alignment mismatch"
    assert np.isfinite(submission["sales"].values).all(), "Submission contains NaN or Inf"
    assert (submission["sales"].values >= 0.0).all(), "Submission contains negative sales"

    sub_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(sub_path, index=False)

    sub_summary = {
        "best_model": best_model,
        "full_train_rows": int(len(train_feat_df)),
        "test_rows": int(len(submission)),
        "retrain_and_predict_sec": round(elapsed, 2),
        "pred_sales_min": float(submission["sales"].min()),
        "pred_sales_median": float(submission["sales"].median()),
        "pred_sales_mean": float(submission["sales"].mean()),
        "pred_sales_max": float(submission["sales"].max()),
        "zero_pred_count": int((submission["sales"] == 0).sum()),
        "submission_path": str(sub_path),
    }
    with open(OUTPUT_DIR / "submission_summary.json", "w", encoding="utf-8") as f:
        json.dump(sub_summary, f, ensure_ascii=False, indent=2)

    print(
        f"[Predict] Saved {sub_path} ({len(submission):,} rows) in {elapsed:.2f}s | "
        f"mean={sub_summary['pred_sales_mean']:.2f}, max={sub_summary['pred_sales_max']:.2f}"
    )
    return sub_summary


if __name__ == "__main__":
    generate_submission()
