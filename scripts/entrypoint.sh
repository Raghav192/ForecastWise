#!/bin/sh
set -e

if [ ! -f "data/processed/hourly_demand_weather.parquet" ] || [ ! -f "artifacts/lightgbm_quantiles.pkl" ]; then
    echo "Processed data or LightGBM artifact missing; bootstrapping recent open data..."
    python scripts/bootstrap_docker.py
fi

exec uvicorn forecastwise.api:app --host 0.0.0.0 --port 8000
