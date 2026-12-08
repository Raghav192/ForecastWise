"""Generate a synthetic daily electricity demand spreadsheet for workshop exercises."""

from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


def generate_synthetic_daily_demand(
    start_date: str = "2026-01-01",
    days: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic synthetic daily demand table in plain-English columns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=days, freq="D")
    ie_holidays = holidays.country_holidays("IE", years=sorted(dates.year.unique().tolist()))

    day_of_year = dates.dayofyear.to_numpy()
    avg_temp_c = 10.5 - 5.0 * np.cos(2 * np.pi * (day_of_year - 20) / 365.0)
    avg_temp_c = np.round(avg_temp_c + rng.normal(0.0, 1.8, size=days), 1)
    rain_mm = np.round(np.clip(rng.exponential(2.5, size=days) - 0.8, 0.0, None), 1)
    wind_kt = np.round(np.clip(rng.normal(11.0, 4.0, size=days), 2.0, 35.0), 1)

    weekday = dates.dayofweek.to_numpy()
    is_weekend = weekday >= 5
    is_holiday = np.array([d.date() in ie_holidays for d in dates], dtype=bool)

    # Synthetic medium-sized business / campus daily consumption (MWh)
    base_mwh = 42.0
    heating_effect = np.maximum(0.0, 15.0 - avg_temp_c) * 1.1
    weekend_drop = np.where(is_weekend, -11.5, 0.0)
    holiday_drop = np.where(is_holiday & ~is_weekend, -9.0, 0.0)
    noise = rng.normal(0.0, 1.6, size=days)

    daily_demand = np.round(
        base_mwh + heating_effect + weekend_drop + holiday_drop + noise, 1
    )

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "day_of_week": dates.strftime("%A"),
            "is_irish_holiday": np.where(is_holiday, "Yes", "No"),
            "avg_temp_c": avg_temp_c,
            "rain_mm": rain_mm,
            "wind_kt": wind_kt,
            "daily_demand_mwh": daily_demand,
        }
    )
    df["yesterday_demand_mwh"] = df["daily_demand_mwh"].shift(1)
    df["last_week_demand_mwh"] = df["daily_demand_mwh"].shift(7)
    return df


def main() -> None:
    df = generate_synthetic_daily_demand()
    csv_path = OUT_DIR / "synthetic_daily_demand.csv"
    xlsx_path = OUT_DIR / "synthetic_daily_demand.xlsx"
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)
    print(f"Generated {len(df)} synthetic days -> {xlsx_path} and {csv_path}")


if __name__ == "__main__":
    main()
