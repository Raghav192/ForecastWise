# Workshop Outline (10 Slides): Practical Electricity Forecasting & Responsible AI

**Audience:** Operations managers, energy coordinators, and SME team members (non-technical).  
**Duration:** 45–60 minutes (including spreadsheet exercise and pre/post quiz).

---

## Slide 1: Title & Goal
- **ForecastWise: Predicting Tomorrow's Electricity Demand Without the Black Box**
- Goal: Learn how to read a probabilistic forecast, test whether an AI tool actually works, and know when *not* to trust it.
- Quick 5-minute pre-workshop quiz.

## Slide 2: Why Forecasting Matters for Energy & Costs
- Electricity prices, peak-tariff charges, and staffing depend on knowing tomorrow's demand curve.
- Why a single number ("4,100 MW") is risky: you need both a **central estimate** and a **range of uncertainty**.

## Slide 3: Open Data Behind ForecastWise
- **Demand:** EirGrid 15-minute Irish grid demand (averaged to hourly MW).
- **Weather:** Met Éireann Dublin Airport hourly temperature, rain, wind, and humidity.
- **Calendar:** Irish public holidays (`holidays` library) + hour of day + weekday.
- *Key caveat:* National demand stands in for a single business meter — the **method** transfers to an SME, not the MW numbers.

## Slide 4: Hands-On Spreadsheet Exercise (10 mins)
- Open `synthetic_daily_demand.xlsx`.
- Spot the 3 biggest patterns in 2 minutes:
  1. Weekdays vs weekends/holidays.
  2. Cold days vs mild days.
  3. Yesterday / same day last week as quick anchors.

## Slide 5: Always Start With a Simple Baseline
- **Seasonal Naive rule:** *"Tomorrow at 6 PM will look like last week at 6 PM."*
- Free, zero AI, hard to beat on routine days.
- **MASE** (Mean Absolute Scaled Error): `< 1.0` means our AI beats the rule of thumb; `> 1.0` means we are worse than doing nothing fancy.

## Slide 6: Reading the Uncertainty Band (`p10`, `p50`, `p90`)
- `p50` (median): half of outcomes should fall above, half below.
- `p10` to `p90` (80% band): 8 out of 10 days should land inside the shaded band.
- Narrow band = confident (steady weekday); wide band = uncertain (cold snap or bank holiday).

## Slide 7: How AI Gets It Wrong — Data Leakage & Random Splits
- **The cheating trap:** Using tomorrow's numbers or daytime readings to "predict" at midnight.
- **Why random splits lie:** Mixing future and past lets models memorise neighbouring hours.
- **Our rule:** Strict time split (train on older years -> validate on 3 months -> test on the final 6 months) and lags >= 24 hours.

## Slide 8: Opening the Black Box With Plain-English Explanations
- Why LightGBM + SHAP beat opaque forecasts: every forecast comes with a plain sentence naming the top 3 drivers (e.g., last week's demand, hour of day, air temperature).
- Also check robustness: what happens if weather forecasts are noisy or missing?

## Slide 9: Honest Results & Limitations
- Compare Seasonal Naive vs LightGBM vs PyTorch LSTM side by side (MAE, MASE, 80% coverage).
- Note limitations openly:
  1. National data is smoother than a single shop or factory meter.
  2. Backtesting used historical observed weather as a proxy for weather forecasts.

## Slide 10: Five Questions to Ask Before Trusting Any AI Tool
- Hand out the 1-page cheat sheet.
- 5-minute post-workshop quiz + short feedback form.
