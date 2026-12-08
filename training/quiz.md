# ForecastWise Workshop Quiz: Reading Forecasts & Spotting AI Risks

Answer these 8 questions in plain language (no maths or coding required).

1. **A forecast for tomorrow says: `p10 = 3,900 MW`, `p50 = 4,100 MW`, `p90 = 4,300 MW`. What does this mean?**
   - A) Demand will definitely be exactly 4,100 MW.
   - B) Our best middle guess is 4,100 MW, and we expect actual demand to fall between 3,900 MW and 4,300 MW about 80% of the time.
   - C) The power grid will shut down if demand crosses 4,300 MW.
   - D) 90% of people will use 4,300 MW.

2. **Why do we compare an AI forecast against a simple rule like "same hour last week" (Seasonal Naive)?**
   - A) Because regulations require two charts.
   - B) To check whether the AI model actually beats a zero-cost rule of thumb before trusting it.
   - C) Because "same hour last week" is always more accurate than weather data.
   - D) To make the spreadsheet look fuller.

3. **At midnight on Tuesday, we want to predict Tuesday's 6:00 PM electricity demand. Which piece of data would cause "data leakage" if used as a model input?**
   - A) Last Tuesday's 6:00 PM demand.
   - B) Monday's 6:00 PM demand.
   - C) Tuesday's 3:00 PM actual demand.
   - D) Whether Tuesday is a public holiday.

4. **Why is random train/test splitting a mistake for daily or hourly demand data?**
   - A) Computers cannot pick random numbers reliably.
   - B) It lets the model peek at tomorrow's weather and demand to predict today, making test accuracy look unrealistically good.
   - C) Random splits use too much memory.
   - D) Random splits delete public holidays.

5. **Our tool uses historical Dublin Airport weather measurements to test accuracy, instead of real historical weather forecasts. How does this affect trust in live use?**
   - A) Live accuracy may be slightly worse than test accuracy because real weather forecasts have errors.
   - B) Live accuracy will automatically be twice as good.
   - C) It makes no difference at all.
   - D) The model can no longer run on weekends.

6. **A model achieves 40 MW average error (MAE) on normal weekdays, but 150 MW error on St Patrick's Day. What is the safest operational takeaway?**
   - A) Turn off the forecast completely.
   - B) Average accuracy hides weak spots — check error separately on holidays and unusual days, and keep human oversight.
   - C) Ignore public holidays in future data.
   - D) Only publish the `p10` number on holidays.

7. **An explanation sentence says: *"Forecast driven mainly by last week's demand (4,200 MW, pushed demand up by 210 MW)."* What does this tell a manager?**
   - A) The model is broken because it looked at last week.
   - B) Which input moved the model's prediction up or down the most for that specific forecast, so you can sanity-check it.
   - C) That last week's bill was wrong.
   - D) That weather never matters.

8. **If ForecastWise is trained on Ireland's national grid demand, can a single café or factory use those exact MW numbers for its own electricity bill?**
   - A) Yes, just divide by 100.
   - B) No — the method transfers to a single business meter, not the national MW numbers; you must retrain on the business's own meter history.
   - C) Yes, as long as the café is in Dublin.
   - D) Only during summer months.

---

## Answer Key

1. **B** — `p50` is the median forecast, and `[p10, p90]` is the 80% uncertainty band (10% chance below `p10`, 10% chance above `p90`).
2. **B** — Always benchmark AI against a simple baseline (MASE < 1.0 means the model beats the naive rule).
3. **C** — At midnight Tuesday, Tuesday 3:00 PM has not happened yet! Using it is data leakage.
4. **B** — Time series must always be split chronologically (past trains, future tests).
5. **A** — Using actual weather in backtests is an optimistic proxy; forecast weather adds noise in production.
6. **B** — Always inspect subgroup errors (holidays, weekends, peak hours), not just one headline average.
7. **B** — Local explanations (like SHAP) surface the top drivers so domain experts can spot nonsense before acting.
8. **B** — National demand smooths out millions of users; an SME must apply the same pipeline to its own meter data.
