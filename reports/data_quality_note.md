# Data Quality Note

- **Aligned date range (UTC)**: `2023-01-01T00:00:00+00:00` to `2026-11-30T23:00:00+00:00`
- **Total hourly records**: `34,320` (1430 days × 24 hours)
- **EirGrid 15-min raw rows downloaded**: `138,240` (`2023-01-01 00:00:00` to `2026-12-08 15:30:00`, duplicates dropped: `0`, NaN 15-min rows dropped: `254`, trailing post-weather rows trimmed when aligning to `2026-11-30`)
- **Missing demand hours before interpolation**: `5`
- **Missing weather hours (temp) before interpolation**: `0`
- **Weather duplicate timestamps dropped**: `0`
- **Weather raw missing values in range**: temp=`0`, rain=`0`, wind=`0`, rhum=`0`
- **Daylight saving transitions observed (`Europe/Dublin`)**: 2023-03-26, 2023-10-29, 2024-03-31, 2024-10-27, 2025-03-30, 2025-10-26, 2026-03-29, 2026-10-25
- **DST handling**: EirGrid `EffectiveTime` uses `Europe/Dublin` local wall clock (spring-forward 01:00-01:45 appears as `NaN`; fall-back emits a single 01:00-01:45 block). Met Eireann `hly532.csv` is in UTC. Both series are normalized to a continuous hourly UTC grid so every forecast day has strictly 24 hours and exact 24h/48h/168h lags, while calendar features (`hour`, `weekday`, `month`, `is_holiday`) are evaluated in `Europe/Dublin` local time.
