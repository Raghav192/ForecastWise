"""Tests for raw data cleaning, DST handling, and Irish holiday flags."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from forecastwise.data import build_hourly_dataset


def test_build_hourly_dataset_handles_dst_duplicates_and_holidays(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Include Spring Forward day 2024-03-31 (01:00..01:45 is NaN in Dublin local time)
    # and St Patrick's Day 2024-03-17 (IE holiday) + a duplicate row
    rows = []
    for ts in pd.date_range("2024-03-16 00:00", "2024-04-02 23:45", freq="15min"):
        val: float | str = 3500.0 + ts.hour * 20.0
        if ts.strftime("%Y-%m-%d %H") == "2024-03-31 01":
            val = ""
        rows.append(
            {
                "EffectiveTime": ts.strftime("%d-%b-%Y %H:%M:%S"),
                "FieldName": "SYSTEM_DEMAND",
                "Region": "ROI",
                "Value": val,
            }
        )
    # Append a duplicate 15-min row
    rows.append(rows[0].copy())
    pd.DataFrame(rows).to_csv(raw_dir / "eirgrid_demand_roi.csv", index=False)

    # Minimal Met Eireann file with metadata preamble
    met_lines = [
        "Station Name: DUBLIN AIRPORT",
        "date,ind,rain,ind,temp,ind,wetb,dewpt,vappr,rhum,msl,ind,wdsp,ind,wddir,ww,w,sun,vis,clht,clamt",
    ]
    for ts_utc in pd.date_range("2024-03-16 00:00", "2024-04-03 00:00", freq="h"):
        dt_str = ts_utc.strftime("%d-%b-%Y %H:%M").lower()
        met_lines.append(
            f"{dt_str},0,0.2,0,9.5,0,8.0,6.5,9.5,82,1012.0,2,11,2,210,0,0,0.0,20000,20,6"
        )
    (raw_dir / "hly532.csv").write_text("\n".join(met_lines) + "\n", encoding="utf-8")

    out_parquet = tmp_path / "processed" / "hourly.parquet"
    note_md = tmp_path / "reports" / "data_quality_note.md"

    df = build_hourly_dataset(raw_dir=raw_dir, out_path=out_parquet, note_path=note_md)
    assert out_parquet.exists()
    assert note_md.exists()
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].is_unique
    assert df[["demand_mw", "temp", "rain", "wind", "rhum"]].isna().sum().sum() == 0

    local_dates = df["timestamp"].dt.tz_convert("Europe/Dublin").dt.strftime("%Y-%m-%d")
    # St Patrick's Day 2024-03-17 in Dublin should be flagged as holiday=1
    st_patricks = df[local_dates == "2024-03-17"]
    assert (st_patricks["is_holiday"] == 1).all()

    # Normal day 2024-03-20 should have is_holiday=0
    normal_day = df[local_dates == "2024-03-20"]
    assert (normal_day["is_holiday"] == 0).all()
