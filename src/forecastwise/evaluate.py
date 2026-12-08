"""Evaluate forecasting models, breakdowns, winter fold, and weather robustness checks."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from forecastwise.data import PROCESSED_PARQUET
from forecastwise.features import (
    CALENDAR_FEATURES,
    FEATURE_COLUMNS,
    LAG_FEATURES,
    TARGET_COLUMN,
    WEATHER_FEATURES,
    build_features,
    split_by_time,
)
from forecastwise.models import (
    ARTIFACTS_DIR,
    SeasonalNaiveModel,
    apply_conformal_offset,
    fit_conformal_offset,
    predict_lightgbm_quantiles,
    predict_torch_lstm,
    train_lightgbm_quantiles,
    train_torch_lstm,
)

REPORTS_DIR = Path("reports")


def mae_mw(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error in MW."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mase_vs_naive(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """Mean Absolute Scaled Error relative to Seasonal Naive predictions."""
    denom = mae_mw(y_true, y_naive)
    if denom == 0:
        return float("nan")
    return mae_mw(y_true, y_pred) / denom


def coverage_80(y_true: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> float:
    """Empirical 80% prediction interval coverage as a percentage (0-100)."""
    return float(np.mean((y_true >= p10) & (y_true <= p90)) * 100.0)


def _day_type_series(df: pd.DataFrame) -> pd.Series:
    """Classify each row into Holiday, Weekend, or Weekday."""
    labels = np.where(
        df["is_holiday"] == 1,
        "Holiday",
        np.where(df["weekday"] >= 5, "Weekend", "Weekday"),
    )
    return pd.Series(labels, index=df.index, name="day_type")


def evaluate_winter_fold(
    feat_df: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame | None:
    """Evaluate a second seasonal fold covering Winter (Dec 2025 - Feb 2026)."""
    clean = feat_df.dropna(subset=list(FEATURE_COLUMNS) + [TARGET_COLUMN]).reset_index(drop=True)
    val_start = pd.Timestamp("2025-09-01 00:00:00", tz="UTC")
    test_start = pd.Timestamp("2025-12-01 00:00:00", tz="UTC")
    test_end = pd.Timestamp("2026-03-01 00:00:00", tz="UTC")

    train_w = clean[clean["timestamp"] < val_start].reset_index(drop=True)
    val_mask = (clean["timestamp"] >= val_start) & (clean["timestamp"] < test_start)
    val_w = clean[val_mask].reset_index(drop=True)
    test_mask = (clean["timestamp"] >= test_start) & (clean["timestamp"] < test_end)
    test_w = clean[test_mask].reset_index(drop=True)
    if len(train_w) < 2000 or len(val_w) < 500 or len(test_w) < 500:
        return None

    y_true = test_w[TARGET_COLUMN].to_numpy(dtype=np.float64)
    y_val = val_w[TARGET_COLUMN].to_numpy(dtype=np.float64)

    naive_pred = SeasonalNaiveModel().predict(test_w)

    lgb_models = train_lightgbm_quantiles(train_w, val_w)
    lgb_val_raw = predict_lightgbm_quantiles(lgb_models, val_w)
    lgb_offset = fit_conformal_offset(y_val, lgb_val_raw, coverage=0.80)
    lgb_raw = predict_lightgbm_quantiles(lgb_models, test_w)
    lgb_cal = apply_conformal_offset(lgb_raw, lgb_offset)

    lstm_bundle = train_torch_lstm(feat_df, train_w, val_w)
    lstm_val_raw = predict_torch_lstm(lstm_bundle, feat_df, val_w)
    lstm_offset = fit_conformal_offset(y_val, lstm_val_raw, coverage=0.80)
    lstm_raw = predict_torch_lstm(lstm_bundle, feat_df, test_w)
    lstm_cal = apply_conformal_offset(lstm_raw, lstm_offset)

    winter_df = pd.DataFrame(
        [
            {
                "model": "Seasonal Naive (lag 168h)",
                "mae_mw": round(mae_mw(y_true, naive_pred), 2),
                "mase": round(mase_vs_naive(y_true, naive_pred, naive_pred), 3),
                "raw_coverage_80_pct": np.nan,
                "coverage_80_pct": np.nan,
                "mean_band_width_mw": np.nan,
            },
            {
                "model": "LightGBM Quantile (CQR-calibrated)",
                "mae_mw": round(mae_mw(y_true, lgb_cal[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lgb_cal[:, 1], naive_pred), 3),
                "raw_coverage_80_pct": round(coverage_80(y_true, lgb_raw[:, 0], lgb_raw[:, 2]), 2),
                "coverage_80_pct": round(coverage_80(y_true, lgb_cal[:, 0], lgb_cal[:, 2]), 2),
                "mean_band_width_mw": round(float(np.mean(lgb_cal[:, 2] - lgb_cal[:, 0])), 2),
            },
            {
                "model": "PyTorch LSTM Quantile (CQR-calibrated)",
                "mae_mw": round(mae_mw(y_true, lstm_cal[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lstm_cal[:, 1], naive_pred), 3),
                "raw_coverage_80_pct": round(
                    coverage_80(y_true, lstm_raw[:, 0], lstm_raw[:, 2]), 2
                ),
                "coverage_80_pct": round(coverage_80(y_true, lstm_cal[:, 0], lstm_cal[:, 2]), 2),
                "mean_band_width_mw": round(float(np.mean(lstm_cal[:, 2] - lstm_cal[:, 0])), 2),
            },
        ]
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    winter_df.to_csv(reports_dir / "winter_fold_results.csv", index=False)
    return winter_df


def evaluate_all(
    parquet_path: Path = PROCESSED_PARQUET,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, pd.DataFrame]:
    """Run test-set evaluation, hourly/day-type breakdowns, and weather robustness checks."""
    raw_df = pd.read_parquet(parquet_path)
    feat_df = build_features(raw_df)
    train_df, val_df, test_df = split_by_time(feat_df)

    y_true = test_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    # 1. Seasonal Naive
    naive = SeasonalNaiveModel()
    naive_pred = naive.predict(test_df)

    # 2. LightGBM Quantiles (raw and validation-calibrated via CQR)
    lgb_bundle = joblib.load(artifacts_dir / "lightgbm_quantiles.pkl")
    lgb_models = lgb_bundle["models"]
    lgb_cqr_offset = float(lgb_bundle.get("cqr_offset", 0.0))
    lgb_raw = predict_lightgbm_quantiles(lgb_models, test_df)
    lgb_preds = apply_conformal_offset(lgb_raw, lgb_cqr_offset)

    # 3. PyTorch LSTM Quantiles (raw and validation-calibrated via CQR)
    lstm_bundle = torch.load(artifacts_dir / "torch_lstm.pt", weights_only=False)
    lstm_cqr_offset = float(lstm_bundle.get("cqr_offset", 0.0))
    lstm_raw = predict_torch_lstm(lstm_bundle, feat_df, test_df, apply_cqr=False)
    lstm_preds = apply_conformal_offset(lstm_raw, lstm_cqr_offset)

    results = pd.DataFrame(
        [
            {
                "model": "Seasonal Naive (lag 168h)",
                "mae_mw": round(mae_mw(y_true, naive_pred), 2),
                "mase": round(mase_vs_naive(y_true, naive_pred, naive_pred), 3),
                "raw_coverage_80_pct": np.nan,
                "coverage_80_pct": np.nan,
                "mean_band_width_mw": np.nan,
                "cqr_offset_mw": np.nan,
            },
            {
                "model": "LightGBM Quantile (CQR-calibrated)",
                "mae_mw": round(mae_mw(y_true, lgb_preds[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lgb_preds[:, 1], naive_pred), 3),
                "raw_coverage_80_pct": round(coverage_80(y_true, lgb_raw[:, 0], lgb_raw[:, 2]), 2),
                "coverage_80_pct": round(coverage_80(y_true, lgb_preds[:, 0], lgb_preds[:, 2]), 2),
                "mean_band_width_mw": round(float(np.mean(lgb_preds[:, 2] - lgb_preds[:, 0])), 2),
                "cqr_offset_mw": round(lgb_cqr_offset, 2),
            },
            {
                "model": "PyTorch LSTM Quantile (CQR-calibrated)",
                "mae_mw": round(mae_mw(y_true, lstm_preds[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lstm_preds[:, 1], naive_pred), 3),
                "raw_coverage_80_pct": round(
                    coverage_80(y_true, lstm_raw[:, 0], lstm_raw[:, 2]), 2
                ),
                "coverage_80_pct": round(
                    coverage_80(y_true, lstm_preds[:, 0], lstm_preds[:, 2]), 2
                ),
                "mean_band_width_mw": round(float(np.mean(lstm_preds[:, 2] - lstm_preds[:, 0])), 2),
                "cqr_offset_mw": round(lstm_cqr_offset, 2),
            },
        ]
    )

    # Error breakdown by Europe/Dublin local hour of day and day type
    eval_df = test_df[["hour", "weekday", "is_holiday"]].copy()
    eval_df["day_type"] = _day_type_series(test_df)
    eval_df["err_naive"] = np.abs(y_true - naive_pred)
    eval_df["err_lgbm"] = np.abs(y_true - lgb_preds[:, 1])
    eval_df["err_lstm"] = np.abs(y_true - lstm_preds[:, 1])

    by_hour = (
        eval_df.groupby("hour", as_index=False)[["err_naive", "err_lgbm", "err_lstm"]]
        .mean()
        .rename(
            columns={
                "hour": "hour_dublin_local",
                "err_naive": "naive_mae_mw",
                "err_lgbm": "lgbm_mae_mw",
                "err_lstm": "lstm_mae_mw",
            }
        )
        .round(2)
    )

    by_day_type = (
        eval_df.groupby("day_type", as_index=False)[["err_naive", "err_lgbm", "err_lstm"]]
        .agg(
            count=("err_lgbm", "count"),
            naive_mae_mw=("err_naive", "mean"),
            lgbm_mae_mw=("err_lgbm", "mean"),
            lstm_mae_mw=("err_lstm", "mean"),
        )
        .round(2)
    )

    # Robustness check: (a) drop weather features, (b) add forecast-like noise to weather
    no_weather_cols = CALENDAR_FEATURES + LAG_FEATURES
    lgb_no_weather = train_lightgbm_quantiles(train_df, val_df, feature_cols=no_weather_cols)
    no_w_offset = fit_conformal_offset(
        val_df[TARGET_COLUMN].to_numpy(dtype=np.float64),
        predict_lightgbm_quantiles(lgb_no_weather, val_df, feature_cols=no_weather_cols),
        coverage=0.80,
    )
    no_weather_preds = predict_lightgbm_quantiles(
        lgb_no_weather, test_df, feature_cols=no_weather_cols, cqr_offset=no_w_offset
    )

    rng = np.random.default_rng(42)
    noisy_test = test_df.copy()
    noisy_test["temp"] = noisy_test["temp"] + rng.normal(0.0, 2.0, size=len(noisy_test))
    noisy_test["rain"] = np.clip(
        noisy_test["rain"] + rng.normal(0.0, 1.0, size=len(noisy_test)), 0.0, None
    )
    noisy_test["wind"] = np.clip(
        noisy_test["wind"] + rng.normal(0.0, 3.0, size=len(noisy_test)), 0.0, None
    )
    noisy_test["rhum"] = np.clip(
        noisy_test["rhum"] + rng.normal(0.0, 8.0, size=len(noisy_test)), 0.0, 100.0
    )
    noisy_lgb_preds = predict_lightgbm_quantiles(
        lgb_models, noisy_test, feature_cols=FEATURE_COLUMNS, cqr_offset=lgb_cqr_offset
    )
    noisy_lstm_preds = predict_torch_lstm(lstm_bundle, feat_df, noisy_test, apply_cqr=True)

    base_lgb_mae = mae_mw(y_true, lgb_preds[:, 1])
    base_lstm_mae = mae_mw(y_true, lstm_preds[:, 1])
    no_weather_mae = mae_mw(y_true, no_weather_preds[:, 1])
    noisy_lgb_mae = mae_mw(y_true, noisy_lgb_preds[:, 1])
    noisy_lstm_mae = mae_mw(y_true, noisy_lstm_preds[:, 1])

    mean_weather_test = test_df.copy()
    for wcol in WEATHER_FEATURES:
        mean_weather_test[wcol] = float(train_df[wcol].mean())
    drop_weather_lstm_preds = predict_torch_lstm(
        lstm_bundle, feat_df, mean_weather_test, apply_cqr=True
    )
    drop_weather_lstm_mae = mae_mw(y_true, drop_weather_lstm_preds[:, 1])

    robustness = pd.DataFrame(
        [
            {
                "scenario": "LightGBM Baseline (with weather)",
                "mae_mw": round(base_lgb_mae, 2),
                "delta_mae_mw": 0.0,
                "mase": round(mase_vs_naive(y_true, lgb_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(coverage_80(y_true, lgb_preds[:, 0], lgb_preds[:, 2]), 2),
            },
            {
                "scenario": "LightGBM Drop Weather (retrained without weather)",
                "mae_mw": round(no_weather_mae, 2),
                "delta_mae_mw": round(no_weather_mae - base_lgb_mae, 2),
                "mase": round(mase_vs_naive(y_true, no_weather_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(y_true, no_weather_preds[:, 0], no_weather_preds[:, 2]), 2
                ),
            },
            {
                "scenario": "LightGBM Noisy Weather (temp+2C, rain+1mm, wind+3kt, rhum+8%)",
                "mae_mw": round(noisy_lgb_mae, 2),
                "delta_mae_mw": round(noisy_lgb_mae - base_lgb_mae, 2),
                "mase": round(mase_vs_naive(y_true, noisy_lgb_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(y_true, noisy_lgb_preds[:, 0], noisy_lgb_preds[:, 2]), 2
                ),
            },
            {
                "scenario": "PyTorch LSTM Baseline (with weather)",
                "mae_mw": round(base_lstm_mae, 2),
                "delta_mae_mw": 0.0,
                "mase": round(mase_vs_naive(y_true, lstm_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(y_true, lstm_preds[:, 0], lstm_preds[:, 2]), 2
                ),
            },
            {
                "scenario": "PyTorch LSTM Drop Weather (train-mean weather)",
                "mae_mw": round(drop_weather_lstm_mae, 2),
                "delta_mae_mw": round(drop_weather_lstm_mae - base_lstm_mae, 2),
                "mase": round(mase_vs_naive(y_true, drop_weather_lstm_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(
                        y_true, drop_weather_lstm_preds[:, 0], drop_weather_lstm_preds[:, 2]
                    ),
                    2,
                ),
            },
            {
                "scenario": "PyTorch LSTM Noisy Weather (temp+2C, rain+1mm, wind+3kt, rhum+8%)",
                "mae_mw": round(noisy_lstm_mae, 2),
                "delta_mae_mw": round(noisy_lstm_mae - base_lstm_mae, 2),
                "mase": round(mase_vs_naive(y_true, noisy_lstm_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(y_true, noisy_lstm_preds[:, 0], noisy_lstm_preds[:, 2]), 2
                ),
            },
        ]
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(reports_dir / "results_table.csv", index=False)
    by_hour.to_csv(reports_dir / "error_by_hour.csv", index=False)
    by_day_type.to_csv(reports_dir / "error_by_day_type.csv", index=False)
    robustness.to_csv(reports_dir / "robustness_check.csv", index=False)

    winter_df = evaluate_winter_fold(feat_df, reports_dir=reports_dir)

    print("\n=== Test Set Results (Jun-Nov 2026) ===")
    print(results.to_string(index=False))
    if winter_df is not None:
        print("\n=== Second Test Fold: Winter (Dec 2025-Feb 2026) ===")
        print(winter_df.to_string(index=False))
    print("\n=== Error by Day Type ===")
    print(by_day_type.to_string(index=False))
    print("\n=== Weather Robustness Check ===")
    print(robustness.to_string(index=False))

    return {
        "results": results,
        "winter_results": winter_df if winter_df is not None else pd.DataFrame(),
        "by_hour": by_hour,
        "by_day_type": by_day_type,
        "robustness": robustness,
    }


if __name__ == "__main__":
    evaluate_all()
