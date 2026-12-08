# ForecastWise

[![CI](https://github.com/Raghav192/ForecastWise/actions/workflows/ci.yml/badge.svg)](https://github.com/Raghav192/ForecastWise/actions/workflows/ci.yml)

ForecastWise is a small, explainable day-ahead electricity demand forecasting service built exclusively on open Irish energy, weather, and calendar data. At midnight, it predicts the next 24 hourly electricity demand values (in MW) alongside an 80% uncertainty band (`p10`–`p90`) and a plain-English explanation of the top three drivers, served through a FastAPI backend backed by PostgreSQL and a single static Chart.js web page in Docker. **National demand stands in for a single business meter: the forecasting method transfers to an SME, not the national MW numbers.**

![ForecastWise Web UI Screenshot](reports/ui_screenshot.png)

## Quick Start

### Option 1: Docker Compose (clean clone)

```bash
cp .env.example .env
# Change API_KEY and POSTGRES_PASSWORD in .env before any public deployment
docker compose up --build
```

Open **http://localhost:8000** in your browser. On a clean clone, `data/processed/` and `artifacts/` do not exist in the repository (both are git-ignored and generated at runtime). When `data/processed/hourly_demand_weather.parquet` or `artifacts/lightgbm_quantiles.pkl` is missing locally, the container entrypoint automatically downloads recent open data, creates `artifacts/`, and trains the LightGBM quantile model on startup.

### Option 2: Local Python 3.11 workflow

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

make data   # Download EirGrid demand & Met Eireann weather, build hourly Parquet
make train  # Train Naive/LightGBM/PyTorch models, evaluate test set, generate SHAP plots
make test   # Run ruff lint + pytest suite (including leakage tests)
make run    # Start FastAPI + UI at http://localhost:8000
```

Query the API directly (using `API_KEY` from your `.env` file):

```bash
curl -H "X-API-Key: $API_KEY" "http://localhost:8000/forecast?date=2026-11-30"
```

## Results

All models were evaluated chronologically with zero test leakage and only demand lags `>= 24h` (`24`, `48`, `168`). Prediction intervals (`p10`, `p90`) are calibrated on the validation split using symmetric Conformalized Quantile Regression (CQR) residuals.

### Primary 6-Month Holdout (`2026-06-01` to `2026-11-30`, 4,392 Hours)

Trained on `2023-01-08` to `2026-02-28` (`27,552` hours) and validated/CQR-calibrated on `2026-03-01` to `2026-05-31` (`2,208` hours).

| Model | MAE (MW) | MASE vs Naive | Raw 80% Coverage | Calibrated 80% Coverage | Mean Band Width (MW) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag 168h) | 134.06 | 1.000 | - | - | - |
| **LightGBM Quantile (CQR `+46.95 MW`)** | **92.47** | **0.690** | 67.94% | **81.31%** | 335.90 |
| PyTorch LSTM Quantile (CQR `+28.91 MW`) | 96.25 | 0.718 | 75.59% | 84.06% | 330.74 |

**Honest comparison:** On the primary 6-month test set, LightGBM (`92.47 MW` MAE, `0.690` MASE, 31.0% lower MAE than Seasonal Naive) **beats** the PyTorch LSTM (`96.25 MW` MAE, `0.718` MASE). Uncalibrated LightGBM quantile trees under-covered (`67.94%`), and validation-set CQR calibration brought LightGBM's 80% band to `81.31%` without touching `p50` accuracy.

### Second Test Fold: Winter (`2025-12-01` to `2026-02-28`, 2,160 Hours)

Because the June–November holdout contains no winter months, a second seasonal fold was trained before `2025-09-01` and validated/CQR-calibrated on `2025-09-01` to `2025-11-30` ([reports/winter_fold_results.csv](reports/winter_fold_results.csv)):

| Model | MAE (MW) | MASE vs Naive | Raw 80% Coverage | Calibrated 80% Coverage | Mean Band Width (MW) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag 168h) | 204.00 | 1.000 | - | - | - |
| LightGBM Quantile (CQR-calibrated) | 119.33 | 0.585 | 54.91% | 71.48% | 321.13 |
| **PyTorch LSTM Quantile (CQR-calibrated)** | **114.63** | **0.562** | 79.21% | **80.88%** | 372.48 |

Winter demand swings are substantially harder (`204.00 MW` Naive MAE vs `134.06 MW` in Jun–Nov), and the PyTorch LSTM slightly outperforms LightGBM in winter (`114.63 MW` vs `119.33 MW`) while keeping `80.88%` coverage.

### Error by Day Type & Dublin Local Hour (`Jun–Nov 2026`)

| Day Type | Test Hours | Seasonal Naive MAE | LightGBM MAE | PyTorch LSTM MAE |
| --- | ---: | ---: | ---: | ---: |
| Weekday | 3,072 | 136.60 MW | **94.39 MW** | 97.62 MW |
| Weekend | 1,249 | 117.00 MW | **87.05 MW** | 93.82 MW |
| Irish Public Holiday | 71 | 324.38 MW | 104.84 MW | 79.99 MW |

> **Small holiday sample note:** The Jun–Nov test period includes only **71 holiday hours** (~3 bank holidays), which is too small a sample to draw conclusions between LightGBM (`104.84 MW`) and PyTorch LSTM (`79.99 MW`).

Selected hourly MAEs by **`Europe/Dublin` local hour** from [reports/error_by_hour.csv](reports/error_by_hour.csv) (lowest overnight, highest mid-afternoon):

| Hour (`Europe/Dublin` local) | Naive MAE (MW) | LightGBM MAE (MW) | PyTorch LSTM MAE (MW) |
| --- | ---: | ---: | ---: |
| 04:00 | 76.79 | 51.49 | 43.39 |
| 08:00 | 133.87 | 82.51 | 97.92 |
| 12:00 | 213.22 | 145.76 | 144.45 |
| 15:00 | 210.83 | 155.41 | 150.09 |
| 18:00 | 148.70 | 110.64 | 115.11 |
| 22:00 | 90.71 | 51.04 | 63.86 |

### Weather Robustness Check (`Jun–Nov 2026`)

Weather features add **5.99 MW** of accuracy for LightGBM (`92.47 MW` with weather vs `98.46 MW` without) and **15.88 MW** for the PyTorch LSTM (`96.25 MW` vs `112.14 MW` with train-mean weather). Adding realistic weather-forecast noise degrades LightGBM by `+3.21 MW`:

| Scenario | MAE (MW) | Change vs Baseline | MASE | Calibrated 80% Coverage |
| --- | ---: | ---: | ---: | ---: |
| LightGBM Baseline (with weather) | 92.47 | 0.00 | 0.690 | 81.31% |
| LightGBM Drop Weather (retrained without weather) | 98.46 | +5.99 | 0.734 | 83.83% |
| LightGBM Noisy Weather (`temp+2°C`, `rain+1mm`, `wind+3kt`, `rhum+8%`) | 95.68 | +3.21 | 0.714 | 82.76% |
| PyTorch LSTM Baseline (with weather) | 96.25 | 0.00 | 0.718 | 84.06% |
| PyTorch LSTM Drop Weather (train-mean weather) | 112.14 | +15.88 | 0.836 | 77.21% |
| PyTorch LSTM Noisy Weather | 98.81 | +2.56 | 0.737 | 83.33% |

### Data Audit Summary

The raw EirGrid download contains `138,240` unique 15-minute rows (`0` duplicate timestamps) spanning `2023-01-01` to `2026-12-08`. Aligning to the overlapping Met Éireann weather window (`2023-01-01` to `2026-11-30`) trims the trailing `960` December rows, leaving `137,280` 15-minute intervals (`1,430` days × `96`) and `34,320` hourly records (`5` missing demand hours and `0` missing weather hours before interpolation). Full details are in [reports/data_quality_note.md](file:///d:/Ireland/Job%20Search/Projects/ForecastWise/reports/data_quality_note.md).

## Explainability (SHAP)

Each forecast request runs `explain_sentence()` to turn the top three SHAP drivers at the day's peak hour into one plain-English sentence. Global and local LightGBM (`p50`) SHAP plots are saved in `reports/`:

![SHAP Global Feature Importance](reports/shap_global_bar.png)
![SHAP Beeswarm Summary](reports/shap_beeswarm.png)
![SHAP Local Waterfall](reports/shap_local_waterfall.png)

## Model Card

- **Intended use**: Educational reference and transparent SME forecasting template demonstrating leakage-free day-ahead demand prediction, calibrated quantile intervals, and plain-language explanations.
- **Inputs & horizon**: At UTC midnight, forecasts the next 24 hours (`00:00`–`23:00` UTC) using strictly pre-midnight demand lags (`24h`, `48h`, `168h`, plus lagged 24h rolling mean), Ireland calendar/holiday flags (`Europe/Dublin`), and hourly weather (`temp`, `rain`, `wind`, `rhum`).
- **Out-of-scope / limits**: Not a real-time grid dispatch or settlement tool; do not apply national MW magnitudes directly to a single SME site without retraining on that site's own meter data.
- **Data licences**:
  - **EirGrid System Demand**: Openly published Ireland (ROI) 15-minute `SYSTEM_DEMAND` via [EirGrid Smart Grid Dashboard](https://www.smartgriddashboard.com/) (and quarter-hourly archive at [EirGrid CMS](https://cms.eirgrid.ie/taxonomy/term/15?page=54)).
  - **Met Éireann Weather**: Dublin Airport Station 532 (`hly532.csv`) from [Met Éireann Historical Data](https://clidata.met.ie/cli/climate_data/webdata/hly532.csv), licensed under **Creative Commons Attribution 4.0 (CC BY 4.0)**.
  - **Irish Public Holidays**: Generated using the Python `holidays` package (`country="IE"`, MIT Licence).

## Limitations

1. **National demand proxy**: Ireland's national grid demand aggregates millions of households, offices, and large energy users (including data centres). Individual SME meters are far noisier and have different load shapes: the *pipeline and validation method* transfer to an SME, not the national MW scale.
2. **Observed weather used as a forecast proxy**: Training and backtesting use historical observed Dublin Airport weather (`hly532.csv`) as if it were a day-ahead weather forecast. Live accuracy will be slightly lower due to real NWP weather forecast error (simulated above at `+3.21 MW` MAE for LightGBM).
3. **Primary holdout excludes winter**: The main 6-month test set covers June–November 2026 only. As shown in the separate Winter fold (`Dec 2025 – Feb 2026`), winter MAE is roughly `25–30 MW` higher and LightGBM's autumn-calibrated CQR band drops to `71.48%` coverage when transitioning into winter cold snaps.

## Workshop Materials (`training/`)

The `training/` directory contains plain-language materials for non-technical energy/AI workshops:
- `training/generate_synthetic_demand.py` -> generates `synthetic_daily_demand.xlsx` / `.csv`
- `training/quiz.md` -> 8-question pre/post quiz on reading forecasts and AI risks
- `training/slides_outline.md` -> 10-slide workshop outline
- `training/cheat_sheet.md` -> 1-page handout: *"Five questions to ask before trusting an AI tool"*
