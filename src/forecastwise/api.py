"""FastAPI service for ForecastWise 24-hour electricity demand forecasts."""

from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import shap
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from forecastwise.data import PROCESSED_PARQUET
from forecastwise.db import init_db, make_engine, make_session_factory, save_forecast
from forecastwise.explain import explain_day_from_model
from forecastwise.features import FEATURE_COLUMNS, build_features
from forecastwise.models import ARTIFACTS_DIR, MODEL_VERSION, predict_lightgbm_quantiles

STATIC_DIR = Path(__file__).resolve().parent / "static"


class HourlyForecast(BaseModel):
    hour: int
    timestamp: str
    p10: float
    p50: float
    p90: float
    temp: float | None = None
    rain: float | None = None
    wind: float | None = None
    rhum: float | None = None
    is_holiday: int | None = None


class ForecastResponse(BaseModel):
    date: str
    model_version: str
    explanation: str
    hourly: list[HourlyForecast]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    earliest_date: str | None
    latest_date: str | None


def get_expected_api_key() -> str:
    return os.getenv("FORECASTWISE_API_KEY") or os.getenv("API_KEY") or "forecastwise-dev-key"


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    expected = get_expected_api_key()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")
    return x_api_key


def _load_resources(
    parquet_path: Path | None = None,
    artifacts_dir: Path | None = None,
    database_url: str | None = None,
) -> dict:
    p_path = parquet_path or Path(os.getenv("FORECASTWISE_PARQUET", str(PROCESSED_PARQUET)))
    a_dir = artifacts_dir or Path(os.getenv("FORECASTWISE_ARTIFACTS_DIR", str(ARTIFACTS_DIR)))

    engine = make_engine(database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    feat_df = None
    earliest_date = None
    latest_date = None
    if p_path.exists():
        raw_df = pd.read_parquet(p_path)
        feat_df = build_features(raw_df)
        valid_df = feat_df.dropna(subset=list(FEATURE_COLUMNS))
        if not valid_df.empty:
            date_counts = valid_df["timestamp"].dt.date.value_counts()
            full_dates = sorted(date_counts[date_counts == 24].index)
            if full_dates:
                earliest_date = full_dates[0].isoformat()
                latest_date = full_dates[-1].isoformat()

    lgb_bundle = None
    shap_explainer = None
    lgb_path = a_dir / "lightgbm_quantiles.pkl"
    if lgb_path.exists():
        lgb_bundle = joblib.load(lgb_path)
        shap_explainer = shap.TreeExplainer(lgb_bundle["models"][0.5])

    return {
        "engine": engine,
        "session_factory": session_factory,
        "feat_df": feat_df,
        "lgb_bundle": lgb_bundle,
        "shap_explainer": shap_explainer,
        "earliest_date": earliest_date,
        "latest_date": latest_date,
    }


def create_app(
    parquet_path: Path | None = None,
    artifacts_dir: Path | None = None,
    database_url: str | None = None,
) -> FastAPI:
    """Create configured FastAPI app (supports overriding paths/DB in tests)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resources = _load_resources(
            parquet_path=parquet_path,
            artifacts_dir=artifacts_dir,
            database_url=database_url,
        )
        application.state.resources = resources
        try:
            yield
        finally:
            resources["engine"].dispose()

    application = FastAPI(title="ForecastWise", version="0.1.0", lifespan=lifespan)

    @application.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request):
        res = request.app.state.resources
        bundle = res.get("lgb_bundle")
        version = bundle["model_version"] if bundle else MODEL_VERSION
        return HealthResponse(
            status="ok",
            model_version=version,
            earliest_date=res.get("earliest_date"),
            latest_date=res.get("latest_date"),
        )

    @application.get("/forecast", response_model=ForecastResponse)
    def forecast(
        request: Request,
        target_date: date = Query(..., alias="date", description="Forecast date (YYYY-MM-DD)"),
        _: str = Depends(require_api_key),
    ):
        res = request.app.state.resources
        feat_df: pd.DataFrame | None = res.get("feat_df")
        lgb_bundle: dict | None = res.get("lgb_bundle")

        if feat_df is None or lgb_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Forecasting model or processed dataset is not available.",
            )

        day_df = (
            feat_df[feat_df["timestamp"].dt.date == target_date]
            .dropna(subset=list(FEATURE_COLUMNS))
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        if len(day_df) != 24:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Complete 24-hour features unavailable for {target_date.isoformat()}. "
                    f"Available range: {res.get('earliest_date')} to {res.get('latest_date')}."
                ),
            )

        feature_cols = tuple(lgb_bundle["feature_cols"])
        models = lgb_bundle["models"]
        model_version = lgb_bundle.get("model_version", MODEL_VERSION)

        preds = predict_lightgbm_quantiles(
            models,
            day_df,
            feature_cols=feature_cols,
            cqr_offset=float(lgb_bundle.get("cqr_offset", 0.0)),
        )
        explanation = explain_day_from_model(
            models[0.5],
            day_df,
            feature_names=feature_cols,
            explainer=res.get("shap_explainer"),
        )

        hourly_items: list[dict] = []
        for idx, row in day_df.iterrows():
            hourly_items.append(
                {
                    "hour": int(row["timestamp"].hour),
                    "timestamp": row["timestamp"].isoformat(),
                    "p10": round(float(preds[idx, 0]), 1),
                    "p50": round(float(preds[idx, 1]), 1),
                    "p90": round(float(preds[idx, 2]), 1),
                    "temp": round(float(row["temp"]), 1),
                    "rain": round(float(row["rain"]), 1),
                    "wind": round(float(row["wind"]), 1),
                    "rhum": round(float(row["rhum"]), 0),
                    "is_holiday": int(row["is_holiday"]),
                }
            )

        session: Session = res["session_factory"]()
        try:
            save_forecast(
                session=session,
                forecast_date=target_date,
                model_version=model_version,
                explanation=explanation,
                hourly=hourly_items,
            )
        finally:
            session.close()

        return ForecastResponse(
            date=target_date.isoformat(),
            model_version=model_version,
            explanation=explanation,
            hourly=[HourlyForecast(**item) for item in hourly_items],
        )

    return application


app = create_app()
