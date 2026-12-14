# Fremont Bridge bicycle counter: insights and 7-day forecast

Data Science intern task: explore hourly bicycle counts from Seattle's Fremont Bridge (1 Jan 2023 – 30 Nov 2026) and forecast daily crossings for **1–7 December 2026**.

| Deliverable | File |
|---|---|
| Task 1: data insights report (2 pages) | [`reports/task1_insights.pdf`](reports/task1_insights.pdf) · [Markdown](reports/task1_insights.md) |
| Task 2: forecast technical report (2 pages) | [`reports/task2_forecast.pdf`](reports/task2_forecast.pdf) · [Markdown](reports/task2_forecast.md) |
| Daily forecast, 1–7 Dec 2026 | [`outputs/forecast_daily_2026-12-01_to_07.csv`](outputs/forecast_daily_2026-12-01_to_07.csv) |
| Hourly forecast (stretch) | [`outputs/forecast_hourly_2026-12-01_to_07.csv`](outputs/forecast_hourly_2026-12-01_to_07.csv) |
| Code | [`src/`](src) · entry point [`run_all.py`](run_all.py) |

## Headline results

**Forecast, 1–7 December 2026** (crossings per day, 80% interval):

| Tue 1 | Wed 2 | Thu 3 | Fri 4 | Sat 5 | Sun 6 | Mon 7 |
|---:|---:|---:|---:|---:|---:|---:|
| **3,013** | **2,797** | **2,684** | **2,047** | **1,418** | **1,315** | **2,213** |
| 2,090–3,525 | 1,820–3,882 | 1,929–3,243 | 1,244–2,878 | 1,033–2,181 | 925–1,851 | 1,554–3,189 |

- **23% lower error (MAE) than the seasonal-naive baseline** over a 52-week rolling-origin backtest (364 forecast days), and lower at every horizon from 1 to 7 days.
- **The baseline falls into the Thanksgiving trap:** "same weekday last week" copies Thanksgiving (765) and Black Friday (1,047) into an ordinary week in December. The model masks holiday-distorted lags.
- The **80% prediction interval was tested on held-out weeks** and covered 92% of actual values.
- **Hourly stretch:** a reconciled hourly forecast with 17% lower MAE than the t − 168 h baseline. Its 24 hours add up exactly to the daily forecast.

**Data findings that change the analysis:**

1. Counts ≥ 1,000 are exported as `"1,071"`, so a plain `read_csv` makes the Total column text and drops those hours as NaN. All four are in 2019, but the loader handles them in case the window is extended.
2. A 133-hour run of zeros (13–17 Nov 2026) is a sensor outage, not missing values that `isna()` would catch.
3. 9 Jul 2025 is an exact 24-hour copy of 2 Jul 2025.
4. On 1 Jul 2025 the east/west sidewalk split jumped from ~37% to ~72% overnight while the total did not change. This looks like a sensor or configuration change, so the sidewalk columns are not comparable across that date.
5. 2026 ridership is +22% year on year.
6. The busiest day in the window is the Seattle World Cup Round of 16 (6 Jul 2026).

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py --csv data/fremont_bridge.csv      # ~2 min; add --no-hourly for ~35 s
./reports/build_pdf.sh                               # optional: rebuild PDFs (pandoc + Chrome)
```

Data: [City of Seattle open data, Fremont Bridge bicycle counter](https://data.seattle.gov/d/65db-xm6k). The CSV used, exported on 14 Dec 2026, is included as `data/fremont_bridge.csv`.

## Method in one screen

```
raw CSV ──► data.py   parse (commas), hourly grid, repair, detect outages/copies,
                      impute (≤3 h linear; longer: same weekday-hour median ±4 weeks)
        ──► eda.py    insights + figures 1–4, 8         → outputs/eda_stats.json
        ──► forecast.py
              daily:  direct 7-day model, lags ≥ 7 days, holiday-cleaned lags,
                      log target relative to 28-day level; Ridge + GBM ensemble
              eval:   52 weekly rolling origins vs seasonal naive, intervals from
                      backtest errors per horizon, out-of-sample coverage check
              hourly: direct GBM shape × daily total (reconciled) vs t−168 h naive
```

## Repository layout

```
data/         fremont_bridge.csv (raw export)
src/          data.py · eda.py · forecast.py · plotstyle.py
figures/      all charts used in the reports
outputs/      cleaned data, backtests, metrics, forecasts (CSV/JSON)
reports/      Task 1 and Task 2 reports (Markdown + PDF)
run_all.py    one command reproduces everything
```

All randomness is seeded (`random_state=0`), so results reproduce exactly.
