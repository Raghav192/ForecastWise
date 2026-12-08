"""Feature engineering and chronological train/validation/test splits."""

from __future__ import annotations

import pandas as pd

LAG_HOURS: tuple[int, ...] = (24, 48, 168)

WEATHER_FEATURES: tuple[str, ...] = ("temp", "rain", "wind", "rhum")
CALENDAR_FEATURES: tuple[str, ...] = ("hour", "weekday", "month", "is_holiday")
LAG_FEATURES: tuple[str, ...] = (
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "demand_roll24_mean",
)

FEATURE_COLUMNS: tuple[str, ...] = CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES
TARGET_COLUMN: str = "demand_mw"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe features for midnight day-ahead 24h forecasting.

    All demand lags and rolling aggregates use offsets >= 24 hours so that
    for any target timestamp on day D (00:00..23:00), no demand observation at
    or after D 00:00 is ever accessed.
    """
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    for lag in LAG_HOURS:
        if lag < 24:
            raise ValueError(f"Lag {lag}h violates the >= 24h leakage rule.")
        out[f"demand_lag_{lag}"] = out[TARGET_COLUMN].shift(lag)

    # Shifted by 24h so window [t-47h .. t-24h] lies strictly before forecast midnight
    out["demand_roll24_mean"] = out[TARGET_COLUMN].shift(24).rolling(24, min_periods=24).mean()

    return out


def compute_split_boundaries(
    df: pd.DataFrame,
    val_months: int = 3,
    test_months: int = 6,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute fixed chronological midnight boundaries for validation and test sets."""
    max_ts = df["timestamp"].max()
    end_midnight = max_ts.normalize() + pd.Timedelta(days=1)
    test_start = end_midnight - pd.DateOffset(months=test_months)
    val_start = test_start - pd.DateOffset(months=val_months)
    return val_start, test_start


def split_by_time(
    df: pd.DataFrame,
    val_months: int = 3,
    test_months: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split feature dataframe chronologically into train, validation, and test sets."""
    clean = df.dropna(subset=list(FEATURE_COLUMNS) + [TARGET_COLUMN]).reset_index(drop=True)
    val_start, test_start = compute_split_boundaries(
        clean, val_months=val_months, test_months=test_months
    )

    train_df = clean[clean["timestamp"] < val_start].reset_index(drop=True)
    val_mask = (clean["timestamp"] >= val_start) & (clean["timestamp"] < test_start)
    val_df = clean[val_mask].reset_index(drop=True)
    test_df = clean[clean["timestamp"] >= test_start].reset_index(drop=True)
    return train_df, val_df, test_df


def build_sequence_windows(
    df: pd.DataFrame,
    target_indices: pd.Index | list[int],
    history_hours: int = 168,
) -> tuple[pd.DataFrame, list[int]]:
    """Verify and return valid row indices that have >= history_hours + 24 prior history."""
    min_idx = history_hours + 24 - 1
    valid = [int(i) for i in target_indices if int(i) >= min_idx]
    return df, valid
