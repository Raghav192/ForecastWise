"""Tests for feature engineering, chronological splits, and leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from forecastwise.features import (
    FEATURE_COLUMNS,
    LAG_HOURS,
    build_features,
    split_by_time,
)


def _make_synthetic_hourly(days: int = 400) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    local = ts.tz_convert("Europe/Dublin")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "demand_mw": [3000.0 + (i % 24) * 50.0 + i * 0.01 for i in range(len(ts))],
            "temp": 10.0,
            "rain": 0.1,
            "wind": 12.0,
            "rhum": 80.0,
            "hour": local.hour,
            "weekday": local.dayofweek,
            "month": local.month,
            "is_holiday": 0,
        }
    )


def test_lags_are_at_least_24_hours():
    assert all(lag >= 24 for lag in LAG_HOURS)
    assert set(LAG_HOURS) >= {24, 48, 168}


def test_no_future_demand_leakage_after_midnight():
    df = _make_synthetic_hourly(days=30)
    origin = pd.Timestamp("2024-01-20 00:00:00", tz="UTC")
    target_end = origin + pd.Timedelta(hours=23)

    baseline = build_features(df)
    baseline_window = baseline.loc[
        (baseline["timestamp"] >= origin) & (baseline["timestamp"] <= target_end),
        list(FEATURE_COLUMNS),
    ].reset_index(drop=True)

    mutated_df = df.copy()
    mutated_df.loc[mutated_df["timestamp"] >= origin, "demand_mw"] = 999_999.0
    mutated = build_features(mutated_df)
    mutated_window = mutated.loc[
        (mutated["timestamp"] >= origin) & (mutated["timestamp"] <= target_end),
        list(FEATURE_COLUMNS),
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(baseline_window, mutated_window)


def test_exact_lag_values():
    df = _make_synthetic_hourly(days=10)
    feats = build_features(df)
    idx = 200
    assert feats.loc[idx, "demand_lag_24"] == pytest.approx(df.loc[idx - 24, "demand_mw"])
    assert feats.loc[idx, "demand_lag_48"] == pytest.approx(df.loc[idx - 48, "demand_mw"])
    assert feats.loc[idx, "demand_lag_168"] == pytest.approx(df.loc[idx - 168, "demand_mw"])


def test_chronological_time_split_order_and_sizes():
    df = build_features(_make_synthetic_hourly(days=400))
    train_df, val_df, test_df = split_by_time(df, val_months=3, test_months=6)

    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0

    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()

    # No timestamp overlap
    all_ts = pd.concat([train_df["timestamp"], val_df["timestamp"], test_df["timestamp"]])
    assert all_ts.is_unique
