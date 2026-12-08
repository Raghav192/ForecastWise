# ForecastWise

ForecastWise is a small, explainable day-ahead electricity demand forecasting service built exclusively on open Irish energy, weather, and calendar data. At midnight, it predicts the next 24 hourly electricity demand values (in MW) alongside an 80% uncertainty band (`p10`–`p90`) and a plain-English explanation of the top three drivers, served through a FastAPI backend backed by PostgreSQL and a single static Chart.js web page in Docker. **National demand stands in for a single business meter: the forecasting method transfers to an SME, not the national MW numbers.**

![ForecastWise Web UI Screenshot](reports/ui_screenshot.png)

## Quick Start

### Option 1: Docker Compose (clean clone)

```bash
cp .env.example .env
docker compose up --build
```

Open **http://localhost:8000** in your browser. If `data/processed/hourly_demand_weather.parquet` or `artifacts/lightgbm_quantiles.pkl` is not present locally, the container entrypoint automatically downloads recent open data and trains the LightGBM quantile model on startup.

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

Query the API directly:

```bash
curl -H "X-API-Key: forecastwise-dev-key" "http://localhost:8000/forecast?date=2026-11-30"
```

## Results (Test Set: Jun 2026 – Nov 2026, 4,392 Hours)

All models were trained chronologically on `2023-01-08` to `2026-02-28` (`27,552` hours), tuned on `2026-03-01` to `2026-05-31` (`2,208` hours), and evaluated once on `2026-06-01` to `2026-11-30` (`4,392` hours) using only demand lags `>= 24h` (`24`, `48`, `168`).

| Model | MAE (MW) | MASE vs Naive | 80% Band Coverage (%) | Mean Band Width (MW) |
| --- | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag 168h) | 134.06 | 1.000 | — | — |
| **LightGBM Quantile** | **92.47** | **0.690** | 67.94% | 242.01 |
| PyTorch LSTM Quantile | 96.25 | 0.718 | **75.59%** | 272.91 |

**Honest comparison:** The PyTorch LSTM model (`96.25 MW` MAE, `0.718` MASE) **does not beat** LightGBM (`92.47 MW` MAE, `0.690` MASE) on point accuracy for this tabular day-ahead task. However, LightGBM's uncalibrated quantile trees under-cover slightly (`67.94%` vs target `80%`), whereas the PyTorch LSTM trained with joint pinball loss achieves closer-to-nominal interval coverage (`75.59%`) and lower MAE on public holidays.

### Error by Day Type (MAE in MW)

| Day Type | Hours | Seasonal Naive | LightGBM | PyTorch LSTM |
| --- | ---: | ---: | ---: | ---: |
| Weekday | 3,072 | 136.60 | 94.39 | 97.62 |
| Weekend | 1,249 | 117.00 | 87.05 | 93.82 |
| Irish Public Holiday | 71 | 324.38 | 104.84 | 79.99 |

Hourly error breakdown is saved in [reports/error_by_hour.csv](reports/error_by_hour.csv), and the data cleaning / DST audit is in [reports/data_quality_note.md](reports/data_quality_note.md).

### Weather Robustness Check

| Scenario | MAE (MW) | Change vs Baseline | MASE | 80% Coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| LightGBM Baseline (with weather) | 92.47 | 0.00 | 0.690 | 67.94% |
| LightGBM Drop Weather (retrained without weather) | 98.46 | +5.99 | 0.734 | 74.70% |
| LightGBM Noisy Weather (`temp + N(0,2°C)`, `rain + N(0,1mm)`, `wind + N(0,3kt)`, `rhum + N(0,8%)`) | 95.68 | +3.21 | 0.714 | 69.06% |
| PyTorch LSTM Baseline (with weather) | 96.25 | 0.00 | 0.718 | 75.59% |
| PyTorch LSTM Drop Weather (train-mean weather) | 112.14 | +15.88 | 0.836 | 68.69% |
| PyTorch LSTM Noisy Weather | 98.81 | +2.56 | 0.737 | 74.91% |

## Explainability (SHAP)

Each forecast request runs `explain_sentence()` to turn the top three SHAP drivers at the day's peak hour into one plain-English sentence. Global and local LightGBM (`p50`) SHAP plots are saved in `reports/`:

![SHAP Global Feature Importance](reports/shap_global_bar.png)
![SHAP Beeswarm Summary](reports/shap_beeswarm.png)
![SHAP Local Waterfall](reports/shap_local_waterfall.png)

## Model Card

- **Intended use**: Educational reference and transparent SME forecasting template demonstrating leakage-free day-ahead demand prediction, quantile uncertainty intervals, and plain-language explanations.
- **Inputs & horizon**: At UTC midnight, forecasts the next 24 hours (`00:00`–`23:00` UTC) using strictly pre-midnight demand lags (`24h`, `48h`, `168h`, plus lagged 24h rolling mean), Ireland calendar/holiday flags (`Europe/Dublin`), and hourly weather (`temp`, `rain`, `wind`, `rhum`).
- **Out-of-scope / limits**: Not a real-time grid dispatch or settlement tool; do not apply national MW magnitudes directly to a single SME site without retraining on that site's own meter data.
- **Data licences**:
  - **EirGrid System Demand**: Openly published Ireland (ROI) 15-minute `SYSTEM_DEMAND` via [EirGrid Smart Grid Dashboard](https://www.smartgriddashboard.com/) (and quarter-hourly archive at [EirGrid CMS](https://cms.eirgrid.ie/taxonomy/term/15?page=54)).
  - **Met Éireann Weather**: Dublin Airport Station 532 (`hly532.csv`) from [Met Éireann Historical Data](https://clidata.met.ie/cli/climate_data/webdata/hly532.csv), licensed under **Creative Commons Attribution 4.0 (CC BY 4.0)**.
  - **Irish Public Holidays**: Generated using the Python `holidays` package (`country="IE"`, MIT Licence).

## Limitations

1. **National demand proxy**: Ireland's national grid demand aggregates millions of households, offices, and large energy users (including data centres). Individual SME meters are far noisier and have different load shapes — the *pipeline and validation method* transfer to an SME, not the national MW scale.
2. **Observed weather used as a forecast proxy**: Training and backtesting use historical observed Dublin Airport weather (`hly532.csv`) as if it were a day-ahead weather forecast. Live accuracy will be slightly lower due to real NWP weather forecast uncertainty (simulated in the robustness check above, adding `+3.21 MW` MAE to LightGBM under realistic noise).
3. **Unadjusted quantile trees**: Raw `p10`/`p90` LightGBM quantile predictions achieved `67.94%` empirical coverage on the test set (below nominal `80%`), indicating that conformal calibration on the validation set would improve band reliability in production.

## Workshop Materials (`training/`)

The `training/` directory contains plain-language materials for non-technical energy/AI workshops:
- `training/generate_synthetic_demand.py` -> generates `synthetic_daily_demand.xlsx` / `.csv`
- `training/quiz.md` -> 8-question pre/post quiz on reading forecasts and AI risks
- `training/slides_outline.md` -> 10-slide workshop outline
- `training/cheat_sheet.md` -> 1-page handout: *"Five questions to ask before trusting an AI tool"*
