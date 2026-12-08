"""Tests for FastAPI endpoints, API key auth, and SQLAlchemy persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from forecastwise.api import create_app
from forecastwise.db import ForecastRecord, ModelRun
from forecastwise.features import FEATURE_COLUMNS, build_features, split_by_time
from forecastwise.models import MODEL_VERSION, QUANTILES, train_lightgbm_quantiles


def _prepare_api_fixtures(tmp_path: Path) -> tuple[Path, Path, str, str]:
    rng = np.random.default_rng(123)
    ts = pd.date_range("2025-01-01", periods=120 * 24, freq="h", tz="UTC")
    local = ts.tz_convert("Europe/Dublin")
    raw = pd.DataFrame(
        {
            "timestamp": ts,
            "demand_mw": (
                3400.0
                + 400.0 * np.sin(2 * np.pi * local.hour / 24.0)
                + rng.normal(0, 20, len(ts))
            ),
            "temp": 11.0,
            "rain": 0.1,
            "wind": 10.0,
            "rhum": 80.0,
            "hour": local.hour,
            "weekday": local.dayofweek,
            "month": local.month,
            "is_holiday": 0,
        }
    )
    parquet_path = tmp_path / "hourly.parquet"
    raw.to_parquet(parquet_path, index=False)

    feat_df = build_features(raw)
    train_df, val_df, test_df = split_by_time(feat_df, val_months=1, test_months=1)
    models = train_lightgbm_quantiles(train_df, val_df)

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    joblib.dump(
        {
            "models": models,
            "feature_cols": list(FEATURE_COLUMNS),
            "quantiles": QUANTILES,
            "model_version": MODEL_VERSION,
        },
        artifacts_dir / "lightgbm_quantiles.pkl",
    )

    db_path = tmp_path / "test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    valid_date = test_df["timestamp"].dt.date.iloc[0].isoformat()
    return parquet_path, artifacts_dir, db_url, valid_date


def test_api_health_auth_forecast_and_persistence(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret-key")
    parquet_path, artifacts_dir, db_url, valid_date = _prepare_api_fixtures(tmp_path)

    app = create_app(
        parquet_path=parquet_path,
        artifacts_dir=artifacts_dir,
        database_url=db_url,
    )
    with TestClient(app) as client:
        # Static HTML page served
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "ForecastWise" in html_resp.text

        # Health endpoint
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["model_version"] == MODEL_VERSION

        # Missing or wrong API key rejected
        assert client.get(f"/forecast?date={valid_date}").status_code == 401
        assert (
            client.get(f"/forecast?date={valid_date}", headers={"X-API-Key": "wrong"}).status_code
            == 401
        )

        # Valid forecast request returns 24 hours + explanation + persists to DB
        resp = client.get(
            f"/forecast?date={valid_date}",
            headers={"X-API-Key": "test-secret-key"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["date"] == valid_date
        assert payload["model_version"] == MODEL_VERSION
        assert len(payload["hourly"]) == 24
        assert "Forecast driven mainly by" in payload["explanation"]
        for item in payload["hourly"]:
            assert item["p10"] <= item["p50"] <= item["p90"]

        # Unknown date returns 404
        resp_404 = client.get(
            "/forecast?date=1999-01-01", headers={"X-API-Key": "test-secret-key"}
        )
        assert resp_404.status_code == 404

    engine = create_engine(db_url)
    with Session(engine) as session:
        runs = session.query(ModelRun).all()
        forecasts = session.query(ForecastRecord).all()
        assert len(runs) == 1
        assert runs[0].model_version == MODEL_VERSION
        assert len(forecasts) == 1
        assert len(forecasts[0].hourly_json) == 24
    engine.dispose()
