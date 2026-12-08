"""Evaluate forecasting models, breakdowns, and weather robustness checks on the test set."""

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
    predict_lightgbm_quantiles,
    predict_torch_lstm,
    train_lightgbm_quantiles,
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

    # 2. LightGBM Quantiles
    lgb_bundle = joblib.load(artifacts_dir / "lightgbm_quantiles.pkl")
    lgb_models = lgb_bundle["models"]
    lgb_preds = predict_lightgbm_quantiles(lgb_models, test_df)

    # 3. PyTorch LSTM Quantiles
    lstm_bundle = torch.load(artifacts_dir / "torch_lstm.pt", weights_only=False)
    lstm_preds = predict_torch_lstm(lstm_bundle, feat_df, test_df)

    results = pd.DataFrame(
        [
            {
                "model": "Seasonal Naive (lag 168h)",
                "mae_mw": round(mae_mw(y_true, naive_pred), 2),
                "mase": round(mase_vs_naive(y_true, naive_pred, naive_pred), 3),
                "coverage_80_pct": np.nan,
                "mean_band_width_mw": np.nan,
            },
            {
                "model": "LightGBM Quantile",
                "mae_mw": round(mae_mw(y_true, lgb_preds[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lgb_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(coverage_80(y_true, lgb_preds[:, 0], lgb_preds[:, 2]), 2),
                "mean_band_width_mw": round(float(np.mean(lgb_preds[:, 2] - lgb_preds[:, 0])), 2),
            },
            {
                "model": "PyTorch LSTM Quantile",
                "mae_mw": round(mae_mw(y_true, lstm_preds[:, 1]), 2),
                "mase": round(mase_vs_naive(y_true, lstm_preds[:, 1], naive_pred), 3),
                "coverage_80_pct": round(
                    coverage_80(y_true, lstm_preds[:, 0], lstm_preds[:, 2]), 2
                ),
                "mean_band_width_mw": round(float(np.mean(lstm_preds[:, 2] - lstm_preds[:, 0])), 2),
            },
        ]
    )

    # Error breakdown by hour of day and day type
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

    # Robustness check: (a) drop weather features (retrain LightGBM without weather),
    # (b) add realistic forecast noise to weather features on test_df
    no_weather_cols = CALENDAR_FEATURES + LAG_FEATURES
    lgb_no_weather = train_lightgbm_quantiles(train_df, val_df, feature_cols=no_weather_cols)
    no_weather_preds = predict_lightgbm_quantiles(
        lgb_no_weather, test_df, feature_cols=no_weather_cols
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
        lgb_models, noisy_test, feature_cols=FEATURE_COLUMNS
    )
    noisy_lstm_preds = predict_torch_lstm(lstm_bundle, feat_df, noisy_test)

    base_lgb_mae = mae_mw(y_true, lgb_preds[:, 1])
    base_lstm_mae = mae_mw(y_true, lstm_preds[:, 1])
    no_weather_mae = mae_mw(y_true, no_weather_preds[:, 1])
    noisy_lgb_mae = mae_mw(y_true, noisy_lgb_preds[:, 1])
    noisy_lstm_mae = mae_mw(y_true, noisy_lstm_preds[:, 1])

    # Also test PyTorch LSTM with weather replaced by training means (weather dropped at test)
    mean_weather_test = test_df.copy()
    for wcol in WEATHER_FEATURES:
        mean_weather_test[wcol] = float(train_df[wcol].mean())
    drop_weather_lstm_preds = predict_torch_lstm(lstm_bundle, feat_df, mean_weather_test)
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

    print("\n=== Test Set Results ===")
    print(results.to_string(index=False))
    print("\n=== Error by Day Type ===")
    print(by_day_type.to_string(index=False))
    print("\n=== Weather Robustness Check ===")
    print(robustness.to_string(index=False))

    return {
        "results": results,
        "by_hour": by_hour,
        "by_day_type": by_day_type,
        "robustness": robustness,
    }


if __name__ == "__main__":
    evaluate_all()
