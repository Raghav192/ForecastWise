"""SQLAlchemy database models and session helpers for ForecastWise."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime

from sqlalchemy import JSON, Date, DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///./forecastwise_local.db")


class Base(DeclarativeBase):
    pass


class ModelRun(Base):
    """Metadata for each trained forecasting model version."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    forecasts: Mapped[list[ForecastRecord]] = relationship(back_populates="model_run")


class ForecastRecord(Base):
    """Persisted 24-hour demand forecast response."""

    __tablename__ = "forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    forecast_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    hourly_json: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )

    model_run: Mapped[ModelRun] = relationship(back_populates="forecasts")


def make_engine(database_url: str | None = None):
    url = database_url or get_database_url()
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def make_session_factory(engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db(engine) -> None:
    Base.metadata.create_all(bind=engine)


def ensure_model_run(
    session: Session,
    model_version: str,
    model_type: str = "lightgbm_quantile",
    notes: str | None = None,
) -> ModelRun:
    """Fetch or create a ModelRun row for model_version."""
    existing = session.query(ModelRun).filter(ModelRun.model_version == model_version).first()
    if existing is not None:
        return existing
    run = ModelRun(model_version=model_version, model_type=model_type, notes=notes)
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def save_forecast(
    session: Session,
    forecast_date: date,
    model_version: str,
    explanation: str,
    hourly: list[dict],
) -> ForecastRecord:
    """Persist a generated forecast to the forecasts table."""
    run = ensure_model_run(session, model_version=model_version)
    record = ForecastRecord(
        forecast_date=forecast_date,
        model_run_id=run.id,
        model_version=model_version,
        explanation=explanation,
        hourly_json=hourly,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record
