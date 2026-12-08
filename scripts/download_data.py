"""Download open electricity demand (EirGrid) and weather (Met Eireann) data."""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path("data/raw")
MET_URL = "https://clidata.met.ie/cli/climate_data/webdata/hly532.csv"
EIRGRID_API_URL = "https://www.smartgriddashboard.com/api/chart/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def download_met_eireann(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download Dublin Airport hourly weather CSV from Met Eireann."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "hly532.csv"
    if out_path.exists() and not force:
        print(f"Met Eireann file already exists: {out_path}")
        return out_path

    print(f"Downloading Met Eireann data from {MET_URL} ...")
    with requests.get(MET_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def _fetch_eirgrid_window(
    session: requests.Session,
    start_dt: date,
    end_dt: date,
    date_range: str,
    max_retries: int = 6,
) -> list[dict]:
    """Fetch one window of 15-minute ROI system demand with retries."""
    params = {
        "region": "ROI",
        "chartType": "demand",
        "dateRange": date_range,
        "dateFrom": f"{start_dt.strftime('%d-%b-%Y')} 00:00",
        "dateTo": f"{end_dt.strftime('%d-%b-%Y')} 23:59",
        "areas": "demandactual",
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(EIRGRID_API_URL, params=params, timeout=25)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("Rows", [])
            if rows:
                return rows
        except (requests.RequestException, ValueError) as exc:
            print(
                f"  Attempt {attempt}/{max_retries} failed for {start_dt}..{end_dt}: {exc}",
                flush=True,
            )
        time.sleep(0.6)
    return []


def _fetch_eirgrid_chunk(
    session: requests.Session,
    start_dt: date,
    end_dt: date,
) -> list[dict]:
    """Fetch a 30-day window, falling back to weekly/daily windows if month fails."""
    rows = _fetch_eirgrid_window(session, start_dt, end_dt, "month", max_retries=6)
    if rows:
        return rows

    print(f"  Falling back to weekly/daily requests for {start_dt}..{end_dt} ...", flush=True)
    collected: list[dict] = []
    cur = start_dt
    while cur <= end_dt:
        wk_end = cur + timedelta(days=6)
        if wk_end <= end_dt:
            wk_rows = _fetch_eirgrid_window(session, cur, wk_end, "week", max_retries=6)
            if wk_rows:
                collected.extend(wk_rows)
                cur = wk_end + timedelta(days=1)
                time.sleep(0.2)
                continue
        day_rows = _fetch_eirgrid_window(session, cur, cur, "day", max_retries=2)
        if day_rows:
            collected.extend(day_rows)
        else:
            print(f"  Warning: no rows returned for {cur}", flush=True)
        cur += timedelta(days=1)
        time.sleep(0.2)
    return collected


def download_eirgrid_demand(
    start_date: date,
    end_date: date,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> Path:
    """Download 15-minute ROI system demand in 30-day windows and save as CSV."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "eirgrid_demand_roi.csv"
    chunks_dir = raw_dir / "eirgrid_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not force:
        print(f"EirGrid demand file already exists: {out_path}")
        return out_path

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # EirGrid dateRange=month returns 30 days ending on dateTo
    cursor = start_date
    all_frames: list[pd.DataFrame] = []
    while cursor <= end_date:
        window_end = min(cursor + timedelta(days=29), end_date)
        # Ensure 29-day span when querying month endpoint, then filter
        query_end = cursor + timedelta(days=29)
        chunk_file = chunks_dir / f"demand_{cursor.isoformat()}_{query_end.isoformat()}.csv"

        if chunk_file.exists() and not force:
            df_chunk = pd.read_csv(chunk_file)
        else:
            print(f"Fetching EirGrid ROI demand: {cursor} to {window_end} ...")
            rows = _fetch_eirgrid_chunk(session, cursor, query_end)
            if not rows:
                raise RuntimeError(
                    f"Could not download EirGrid demand for {cursor}..{query_end}. "
                    "See data/README.md for manual download instructions."
                )
            df_chunk = pd.DataFrame(rows)
            df_chunk.to_csv(chunk_file, index=False)
            time.sleep(0.4)

        all_frames.append(df_chunk)
        cursor = query_end + timedelta(days=1)

    df = pd.concat(all_frames, ignore_index=True)
    df = df.drop_duplicates(subset=["EffectiveTime", "FieldName", "Region"])
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} EirGrid rows to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ForecastWise open datasets.")
    parser.add_argument(
        "--start-date",
        default="2023-01-01",
        help="Start date (YYYY-MM-DD) for EirGrid demand (default: 2023-01-01).",
    )
    parser.add_argument(
        "--end-date",
        default="2026-11-30",
        help="End date (YYYY-MM-DD) for EirGrid demand (default: 2026-11-30).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    start_dt = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(args.end_date, "%Y-%m-%d").date()

    download_met_eireann(force=args.force)
    download_eirgrid_demand(start_dt, end_dt, force=args.force)


if __name__ == "__main__":
    main()
