# Data Sources & Instructions

Raw data files are excluded from Git (`.gitignore`). Place downloaded files in `data/raw/` or run `python scripts/download_data.py`.

## 1. Ireland System Demand (15-minute MW)
- **Source**: EirGrid Smart Grid Dashboard & EirGrid Quarter-Hourly System Data
- **Recent CSV by date range**: https://www.smartgriddashboard.com/
- **Historical quarter-hourly Excel/CSV archive**: https://cms.eirgrid.ie/taxonomy/term/15?page=54
- **Target column**: System Demand (MW), resampled to hourly mean over at least 3 full recent years.
- **Expected location**: `data/raw/eirgrid_demand_*.csv` or `data/raw/eirgrid_demand_*.xlsx`

## 2. Hourly Weather (Dublin Airport, Station 532)
- **Source**: Met Éireann Historical Data (Creative Commons Attribution 4.0)
- **Exact URL**: https://clidata.met.ie/cli/climate_data/webdata/hly532.csv
- **Fields used**: `date`, `temp` (air temperature °C), `rain` (precipitation mm), `wdsp` (mean wind speed kt), `rhum` (relative humidity %).
- **Expected location**: `data/raw/hly532.csv`

## 3. Irish Public Holidays
- **Source**: Python `holidays` package (`country="IE"`)
- Generated automatically during feature/data processing.
