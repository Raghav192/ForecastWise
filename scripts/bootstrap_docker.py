"""Bootstrap processed Parquet and LightGBM artifact when starting from a clean clone."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import joblib

from forecastwise.data import PROCESSED_PARQUET, build_hourly_dataset
from forecastwise.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features, split_by_time
from forecastwise.models import (
    ARTIFACTS_DIR,
    MODEL_VERSION,
    QUANTILES,
    fit_conformal_offset,
    predict_lightgbm_quantiles,
    train_lightgbm_quantiles,
)
from scripts.download_data import download_eirgrid_demand, download_met_eireann


def main() -> None:
    if not PROCESSED_PARQUET.exists():
        end_dt = date.today() - timedelta(days=1)
        start_dt = end_dt - timedelta(days=365)
        download_met_eireann()
        download_eirgrid_demand(start_dt, end_dt)
        build_hourly_dataset()

    lgb_path = ARTIFACTS_DIR / "lightgbm_quantiles.pkl"
    if not lgb_path.exists():
        import pandas as pd

        raw_df = pd.read_parquet(PROCESSED_PARQUET)
        feat_df = build_features(raw_df)
        train_df, val_df, _ = split_by_time(feat_df, val_months=2, test_months=2)
        models = train_lightgbm_quantiles(train_df, val_df)
        val_preds = predict_lightgbm_quantiles(models, val_df)
        cqr_offset = fit_conformal_offset(
            val_df[TARGET_COLUMN].to_numpy(), val_preds, coverage=0.80
        )
        Path(ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": models,
                "feature_cols": list(FEATURE_COLUMNS),
                "quantiles": QUANTILES,
                "model_version": MODEL_VERSION,
                "cqr_offset": cqr_offset,
            },
            lgb_path,
        )
        print(f"Bootstrapped LightGBM artifact at {lgb_path}")


if __name__ == "__main__":
    main()
