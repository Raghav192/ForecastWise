"""Load, clean, merge, and document EirGrid demand and Met Eireann weather data."""

from __future__ import annotations

from pathlib import Path

import holidays
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_PARQUET = Path("data/processed/hourly_demand_weather.parquet")
DATA_QUALITY_NOTE = Path("reports/data_quality_note.md")


def _find_met_header_row(csv_path: Path) -> int:
    """Return the 0-based line index of the CSV header in a Met Eireann file."""
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if line.lower().startswith("date,"):
                return idx
    raise ValueError(f"Could not find 'date,' header in {csv_path}")


def load_eirgrid_demand(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, int | str]]:
    """Load 15-minute EirGrid ROI demand and resample to hourly UTC mean."""
    combined_path = raw_dir / "eirgrid_demand_roi.csv"
    if combined_path.exists():
        raw_df = pd.read_csv(combined_path)
    else:
        chunk_files = sorted((raw_dir / "eirgrid_chunks").glob("*.csv"))
        if not chunk_files:
            chunk_files = sorted(raw_dir.glob("eirgrid_demand_*.csv"))
        if not chunk_files:
            raise FileNotFoundError(
                f"No EirGrid demand CSV files found in {raw_dir}. "
                "Run 'python scripts/download_data.py' or see data/README.md."
            )
        raw_df = pd.concat((pd.read_csv(p) for p in chunk_files), ignore_index=True)

    raw_rows = len(raw_df)
    dup_count = int(raw_df.duplicated(subset=["EffectiveTime"]).sum())
    raw_df = raw_df.drop_duplicates(subset=["EffectiveTime"]).copy()

    raw_df["Value"] = pd.to_numeric(raw_df["Value"], errors="coerce")
    nan_15m = int(raw_df["Value"].isna().sum())
    raw_df = raw_df.dropna(subset=["Value"]).copy()

    # EirGrid dashboard EffectiveTime is Europe/Dublin local clock.
    # Spring-forward 01:00..01:45 appears as NaN (already dropped above);
    # ambiguous fall-back hour appears once in the API output (treat as first/IST=False).
    dt_naive = pd.to_datetime(raw_df["EffectiveTime"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
    invalid_ts = int(dt_naive.isna().sum())
    raw_df = raw_df.loc[dt_naive.notna()].copy()
    dt_naive = dt_naive.loc[dt_naive.notna()]

    dt_dublin = dt_naive.dt.tz_localize(
        "Europe/Dublin",
        ambiguous=False,
        nonexistent="NaT",
    )
    nonexistent_dst = int(dt_dublin.isna().sum())
    valid_mask = dt_dublin.notna()
    raw_df = raw_df.loc[valid_mask].copy()
    raw_df["timestamp"] = dt_dublin.loc[valid_mask].dt.tz_convert("UTC").dt.floor("h")

    hourly = (
        raw_df.groupby("timestamp", as_index=False)["Value"]
        .mean()
        .rename(columns={"Value": "demand_mw"})
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    stats: dict[str, int | str] = {
        "eirgrid_raw_15m_rows": raw_rows,
        "eirgrid_duplicate_15m_rows": dup_count,
        "eirgrid_nan_15m_rows": nan_15m,
        "eirgrid_invalid_timestamps": invalid_ts,
        "eirgrid_nonexistent_dst_rows": nonexistent_dst,
        "eirgrid_hourly_rows": len(hourly),
        "eirgrid_raw_min_date": str(dt_naive.min()),
        "eirgrid_raw_max_date": str(dt_naive.max()),
    }
    return hourly, stats


def load_met_eireann_weather(
    raw_dir: Path = RAW_DIR,
    start_utc: pd.Timestamp | None = None,
    end_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load Met Eireann hourly Dublin Airport weather CSV (UTC)."""
    weather_path = raw_dir / "hly532.csv"
    if not weather_path.exists():
        raise FileNotFoundError(
            f"Weather file not found: {weather_path}. "
            "Run 'python scripts/download_data.py' or see data/README.md."
        )

    header_row = _find_met_header_row(weather_path)
    df = pd.read_csv(
        weather_path,
        skiprows=header_row,
        usecols=["date", "temp", "rain", "wdsp", "rhum"],
        low_memory=False,
    )
    df["timestamp"] = pd.to_datetime(df["date"], format="%d-%b-%Y %H:%M", utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).drop(columns=["date"])

    if start_utc is not None:
        df = df[df["timestamp"] >= start_utc]
    if end_utc is not None:
        df = df[df["timestamp"] <= end_utc]

    dup_count = int(df.duplicated(subset=["timestamp"]).sum())
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for col in ["temp", "rain", "wdsp", "rhum"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.rename(columns={"wdsp": "wind"})

    stats = {
        "weather_rows_in_range": len(df),
        "weather_duplicate_rows": dup_count,
        "weather_missing_temp": int(df["temp"].isna().sum()),
        "weather_missing_rain": int(df["rain"].isna().sum()),
        "weather_missing_wind": int(df["wind"].isna().sum()),
        "weather_missing_rhum": int(df["rhum"].isna().sum()),
    }
    return df, stats


def add_calendar_and_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach hour, weekday, month, and Irish public holiday flag from Europe/Dublin time."""
    out = df.copy()
    local_ts = out["timestamp"].dt.tz_convert("Europe/Dublin")
    out["hour"] = local_ts.dt.hour.astype("int16")
    out["weekday"] = local_ts.dt.dayofweek.astype("int8")
    out["month"] = local_ts.dt.month.astype("int8")

    years = sorted(local_ts.dt.year.unique().tolist())
    ie_holidays = holidays.country_holidays("IE", years=years)
    local_dates = local_ts.dt.date
    out["is_holiday"] = local_dates.map(lambda d: int(d in ie_holidays)).astype("int8")
    return out


def build_hourly_dataset(
    raw_dir: Path = RAW_DIR,
    out_path: Path = PROCESSED_PARQUET,
    note_path: Path = DATA_QUALITY_NOTE,
) -> pd.DataFrame:
    """Clean, merge, interpolate minor gaps, and write hourly Parquet + data quality note."""
    demand_df, demand_stats = load_eirgrid_demand(raw_dir)
    weather_all, _ = load_met_eireann_weather(raw_dir=raw_dir)
    start_utc = max(demand_df["timestamp"].min(), weather_all["timestamp"].min())
    raw_end = min(demand_df["timestamp"].max(), weather_all["timestamp"].max())
    # Align end_utc to the last complete 23:00 UTC hour within the overlapping range
    end_utc = raw_end.floor("D") - pd.Timedelta(hours=1) if raw_end.hour < 23 else raw_end

    weather_df, weather_stats = load_met_eireann_weather(
        raw_dir=raw_dir,
        start_utc=start_utc,
        end_utc=end_utc,
    )
    demand_mask = (demand_df["timestamp"] >= start_utc) & (demand_df["timestamp"] <= end_utc)
    demand_df = demand_df[demand_mask]

    full_index = pd.date_range(start=start_utc, end=end_utc, freq="h", tz="UTC")
    merged = pd.DataFrame({"timestamp": full_index})
    merged = merged.merge(demand_df, on="timestamp", how="left")
    merged = merged.merge(weather_df, on="timestamp", how="left")

    missing_demand_hours = int(merged["demand_mw"].isna().sum())
    missing_weather_hours = int(merged["temp"].isna().sum())

    # Interpolate minor gaps smoothly; fill any remaining edge gaps
    numeric_cols = ["demand_mw", "temp", "rain", "wind", "rhum"]
    for col in numeric_cols:
        merged[col] = merged[col].interpolate(method="linear", limit=12)
        merged[col] = merged[col].ffill().bfill()

    merged = add_calendar_and_holiday_features(merged)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)

    # Identify DST transition dates present in range for the data quality note
    local_dates = merged["timestamp"].dt.tz_convert("Europe/Dublin")
    offsets = local_dates.map(lambda ts: ts.utcoffset().total_seconds() if ts.utcoffset() else 0.0)
    dst_jumps = merged.loc[offsets.diff().abs() > 0, "timestamp"].dt.strftime("%Y-%m-%d").tolist()

    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_lines = [
        "# Data Quality Note",
        "",
        f"- **Aligned date range (UTC)**: `{start_utc.isoformat()}` to `{end_utc.isoformat()}`",
        f"- **Total hourly records**: `{len(merged):,}` ({len(merged) // 24} days × 24 hours)",
        (
            f"- **EirGrid 15-min raw rows downloaded**: `{demand_stats['eirgrid_raw_15m_rows']:,}` "
            f"(`{demand_stats['eirgrid_raw_min_date']}` to "
            f"`{demand_stats['eirgrid_raw_max_date']}`, "
            f"duplicates dropped: `{demand_stats['eirgrid_duplicate_15m_rows']}`, "
            f"NaN 15-min rows dropped: `{demand_stats['eirgrid_nan_15m_rows']}`, "
            f"trailing post-weather rows trimmed when aligning to `{end_utc.date().isoformat()}`)"
        ),
        f"- **Missing demand hours before interpolation**: `{missing_demand_hours}`",
        f"- **Missing weather hours (temp) before interpolation**: `{missing_weather_hours}`",
        f"- **Weather duplicate timestamps dropped**: `{weather_stats['weather_duplicate_rows']}`",
        (
            f"- **Weather raw missing values in range**: "
            f"temp=`{weather_stats['weather_missing_temp']}`, "
            f"rain=`{weather_stats['weather_missing_rain']}`, "
            f"wind=`{weather_stats['weather_missing_wind']}`, "
            f"rhum=`{weather_stats['weather_missing_rhum']}`"
        ),
        (
            "- **Daylight saving transitions observed (`Europe/Dublin`)**: "
            f"{', '.join(dst_jumps) if dst_jumps else 'None'}"
        ),
        (
            "- **DST handling**: EirGrid `EffectiveTime` uses `Europe/Dublin` local wall clock "
            "(spring-forward 01:00-01:45 appears as `NaN`; fall-back emits a single "
            "01:00-01:45 block). Met Eireann `hly532.csv` is in UTC. Both series are normalized "
            "to a continuous hourly UTC grid so every forecast day has strictly 24 hours and exact "
            "24h/48h/168h lags, while calendar features (`hour`, `weekday`, `month`, `is_holiday`) "
            "are evaluated in `Europe/Dublin` local time."
        ),
    ]
    note_path.write_text("\n".join(note_lines) + "\n", encoding="utf-8")
    print(f"Saved hourly dataset ({len(merged):,} rows) to {out_path}")
    print(f"Saved data quality note to {note_path}")
    return merged


if __name__ == "__main__":
    build_hourly_dataset()
