"""Tests for models, evaluation metrics, and plain-English explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastwise.evaluate import coverage_80, mae_mw, mase_vs_naive
from forecastwise.explain import explain_sentence
from forecastwise.features import FEATURE_COLUMNS, build_features, split_by_time
from forecastwise.models import (
    SeasonalNaiveModel,
    apply_conformal_offset,
    fit_conformal_offset,
    predict_lightgbm_quantiles,
    predict_torch_lstm,
    train_lightgbm_quantiles,
    train_torch_lstm,
)


def _synthetic_feature_data(days: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    local = ts.tz_convert("Europe/Dublin")
    hours = local.hour.to_numpy()
    temp = 10.0 + 5.0 * np.sin(2 * np.pi * hours / 24.0)
    demand = 3500.0 + 600.0 * np.sin(2 * np.pi * (hours - 7) / 24.0) - 20.0 * temp
    demand += rng.normal(0.0, 25.0, size=len(ts))

    raw = pd.DataFrame(
        {
            "timestamp": ts,
            "demand_mw": demand,
            "temp": temp,
            "rain": rng.exponential(0.2, size=len(ts)),
            "wind": rng.uniform(5.0, 20.0, size=len(ts)),
            "rhum": rng.uniform(65.0, 95.0, size=len(ts)),
            "hour": local.hour,
            "weekday": local.dayofweek,
            "month": local.month,
            "is_holiday": 0,
        }
    )
    return build_features(raw)


def test_metrics_and_coverage():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    pred = np.array([110.0, 190.0, 310.0, 390.0])
    naive = np.array([120.0, 180.0, 320.0, 380.0])
    assert mae_mw(y, pred) == pytest.approx(10.0)
    assert mase_vs_naive(y, pred, naive) == pytest.approx(0.5)
    assert coverage_80(y, pred - 15.0, pred + 15.0) == pytest.approx(100.0)
    assert coverage_80(y, pred - 5.0, pred + 5.0) == pytest.approx(0.0)

    # CQR validation offset should widen under-covering intervals to hit ~80%
    val_preds = np.column_stack([pred - 5.0, pred, pred + 5.0])
    offset = fit_conformal_offset(y, val_preds, coverage=0.80)
    assert offset >= 5.0
    cal_preds = apply_conformal_offset(val_preds, offset)
    assert coverage_80(y, cal_preds[:, 0], cal_preds[:, 2]) >= 80.0


def test_explain_sentence_top_three_drivers():
    shap_vals = np.zeros(len(FEATURE_COLUMNS))
    shap_vals[FEATURE_COLUMNS.index("demand_lag_168")] = 210.0
    shap_vals[FEATURE_COLUMNS.index("temp")] = -85.0
    shap_vals[FEATURE_COLUMNS.index("hour")] = 140.0

    row = pd.Series(
        {
            "hour": 18,
            "weekday": 1,
            "month": 11,
            "is_holiday": 0,
            "temp": 6.4,
            "rain": 0.0,
            "wind": 12.0,
            "rhum": 85.0,
            "demand_lag_24": 4100.0,
            "demand_lag_48": 4050.0,
            "demand_lag_168": 4200.0,
            "demand_roll24_mean": 3900.0,
        }
    )
    sentence = explain_sentence(shap_vals, row, FEATURE_COLUMNS)
    assert sentence.startswith("Forecast driven mainly by ")
    assert "last week's demand" in sentence
    assert "time of day" in sentence
    assert "air temperature" in sentence
    assert "210 MW" in sentence


def test_models_train_and_predict_monotonic_quantiles():
    feat_df = _synthetic_feature_data(days=320)
    train_df, val_df, test_df = split_by_time(feat_df, val_months=2, test_months=2)

    naive = SeasonalNaiveModel()
    naive_pred = naive.predict(test_df)
    assert len(naive_pred) == len(test_df)

    lgb_models = train_lightgbm_quantiles(train_df, val_df)
    lgb_preds = predict_lightgbm_quantiles(lgb_models, test_df)
    assert lgb_preds.shape == (len(test_df), 3)
    assert np.all(lgb_preds[:, 0] <= lgb_preds[:, 1])
    assert np.all(lgb_preds[:, 1] <= lgb_preds[:, 2])

    lstm_bundle = train_torch_lstm(feat_df, train_df, val_df, epochs=2, batch_size=256)
    lstm_preds = predict_torch_lstm(lstm_bundle, feat_df, test_df)
    assert lstm_preds.shape == (len(test_df), 3)
    assert np.all(lstm_preds[:, 0] <= lstm_preds[:, 1])
    assert np.all(lstm_preds[:, 1] <= lstm_preds[:, 2])


def test_evaluate_and_shap_reports_end_to_end(tmp_path):
    import joblib
    import torch

    from forecastwise.evaluate import evaluate_all
    from forecastwise.explain import generate_shap_reports
    from forecastwise.models import MODEL_VERSION, QUANTILES

    feat_df = _synthetic_feature_data(days=320)
    raw_cols = [
        "timestamp",
        "demand_mw",
        "temp",
        "rain",
        "wind",
        "rhum",
        "hour",
        "weekday",
        "month",
        "is_holiday",
    ]
    parquet_path = tmp_path / "hourly.parquet"
    feat_df[raw_cols].to_parquet(parquet_path, index=False)

    train_df, val_df, _ = split_by_time(feat_df, val_months=2, test_months=2)
    lgb_models = train_lightgbm_quantiles(train_df, val_df)
    lstm_bundle = train_torch_lstm(feat_df, train_df, val_df, epochs=2, batch_size=256)

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    joblib.dump(
        {
            "models": lgb_models,
            "feature_cols": list(FEATURE_COLUMNS),
            "quantiles": QUANTILES,
            "model_version": MODEL_VERSION,
        },
        artifacts_dir / "lightgbm_quantiles.pkl",
    )
    torch.save(lstm_bundle, artifacts_dir / "torch_lstm.pt")

    reports_dir = tmp_path / "reports"
    outputs = evaluate_all(
        parquet_path=parquet_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
    )
    assert len(outputs["results"]) == 3
    assert (reports_dir / "results_table.csv").exists()
    assert (reports_dir / "error_by_hour.csv").exists()
    assert (reports_dir / "error_by_day_type.csv").exists()
    assert (reports_dir / "robustness_check.csv").exists()

    plots = generate_shap_reports(
        parquet_path=parquet_path,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        sample_size=50,
    )
    assert plots["bar"].exists()
    assert plots["beeswarm"].exists()
    assert plots["waterfall"].exists()
