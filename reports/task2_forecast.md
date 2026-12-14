---
title: "7-day forecast of daily crossings, 1–7 December 2026 (Task 2)"
subtitle: "Input: the Total column only · trained on 1 Jan 2023 – 30 Nov 2026"
---

## Result

| Date | Day | **Forecast** | 80% interval | Seasonal naive (same weekday last week) |
|---|---|---:|---:|---:|
| 1 Dec | Tue | **3,013** | 2,090 – 3,525 | 2,417 |
| 2 Dec | Wed | **2,797** | 1,820 – 3,882 | 1,577 *(day before Thanksgiving)* |
| 3 Dec | Thu | **2,684** | 1,929 – 3,243 | **765** *(Thanksgiving)* |
| 4 Dec | Fri | **2,047** | 1,244 – 2,878 | **1,047** *(Black Friday)* |
| 5 Dec | Sat | **1,418** | 1,033 – 2,181 | 1,987 |
| 6 Dec | Sun | **1,315** | 925 – 1,851 | 1,202 |
| 7 Dec | Mon | **2,213** | 1,554 – 3,189 | 1,777 |

![](../figures/fig5_forecast_daily.png){width=68%}

**The baseline trap.** The required baseline copies 24–30 November, which was Thanksgiving week. For 2–4 December it therefore predicts the holiday dip (765 on a normal Thursday), when there is no holiday in the forecast week. This is the largest single error in the problem. My model avoids it by design (see below).

## Approach

**Direct multi-step model.** Every input is at least 7 days old, so one model forecasts all 7 days at once. It never feeds its own predictions back in, so errors cannot compound across the week.

**Features** (all derived from the Total and the date): day of week; annual seasonality (Fourier terms); US holidays split into major and minor (Task 1 shows they behave differently), plus the days before and after a holiday and the Christmas–New Year week; the same weekday 1–4 weeks earlier; and the recent 7- and 28-day level.

**Two design choices that mattered:**

1. **Holiday-cleaned lags.** If a past day used as an input was a holiday, or the day before or after one, it is masked and replaced by the median of the clean same-weekday values. Without this, "last Thursday" means Thanksgiving.
2. **Level-normalised target.** The model predicts log(count) *relative to the last 28-day level*, so it learns the *shape* (weekday, season, holidays) and the level carries the trend. With ridership +22% year on year, the first version of the model under-forecast by about 8% on average. After this change the backtest bias is close to zero.

**Models.** I used Ridge regression and gradient boosting (scikit-learn `HistGradientBoostingRegressor`), both on the log scale, and submitted the **average of the two**. Ridge and the ensemble tie on MAE. The ensemble has the lowest RMSE and MAPE, and averaging two different kinds of model is more robust than trusting either one alone.

## Evaluation: 52-week rolling-origin backtest

A single train/test split would test one week of one season. Instead, the backtest takes every Monday from 1 Dec 2025 to 23 Nov 2026 as a forecast origin (52 origins, 364 forecast days). At each origin it retrains on data up to that day only and forecasts the next 7 days, exactly as in the task.

| Model | MAE/day | RMSE | MAPE | Bias | MAE vs naive |
|---|---:|---:|---:|---:|---:|
| **Ensemble, submitted** | **596** | **802** | **21.7%** | −29 | **0.77** |
| Ridge | 590 | 809 | 22.1% | −3 | 0.76 |
| Gradient boosting | 640 | 851 | 22.8% | −55 | 0.83 |
| 4-week weekday median | 650 | 868 | 25.7% | +42 | 0.84 |
| Seasonal naive (baseline) | 772 | 1,047 | 29.7% | −1 | 1.00 |

- **23% lower MAE than the baseline**, and better at every horizon from 1 to 7 days ahead (`figures/fig6_mae_by_horizon.png`).
- In weeks that contain or follow a holiday, the gain grows to 26%.
- **On the same calendar week in earlier years (1–7 Dec)**, the baseline's MAPE was 51%, 53% and 27% (2023, 2024, 2025). The model's was 39%, 35% and 11%. The baseline also fell into the Thanksgiving trap in 2024.
- **The intervals were tested, not just computed.** The 80% interval comes from the backtest's own errors at each horizon. When I built it from the first 26 weeks and tested it on the last 26, it covered **92%** of actual values. That means it is slightly conservative, which is the safer way to be wrong.

## Limitations and next steps

- **Weather is the biggest missing driver.** The largest backtest misses are one-day drops to about half the forecast (for example 14–15 April 2026), which looks like rain. Counts alone cannot predict this. A daily precipitation forecast would be the first input to add (it is out of scope here, because only Total was allowed).
- **Growth regime.** If the 2026 growth partly reflects the measurement change seen on 1 July 2025 (Task 1), the level could shift again. The 28-day level adapts within weeks.
- **Retrain weekly.** The full pipeline runs in about 2 minutes. `outputs/forecast_daily_*.csv` includes every model's forecast, so the forecasts can be scored against the actual December data once it is published.

## Stretch: hourly forecast (168 hours)

**What changed in the approach:**

- **Two seasonal cycles.** Hourly data has a daily cycle inside the weekly one. The baseline becomes t − 168 h, and the features add hour of day, with separate hour effects for workdays and days off, plus lags of 1–4 weeks at the same hour.
- **Different error behaviour.** Night hours are near zero, so percentage errors become meaningless there. I report MAE and WAPE instead of MAPE.
- **Consistency between the two forecasts.** An independent hourly model's 24 hours do not add up to the daily forecast. I **reconcile** the two: the hourly model supplies the *shape* of each day and the daily model supplies the *total*. The submitted hourly forecast therefore adds up exactly to the daily table above.

| 26 fortnightly origins | MAE per hour | WAPE | vs naive |
|---|---:|---:|---:|
| Direct hourly gradient boosting | 30.8 | 21.3% | 0.83 |
| **Reconciled (submitted)** | **30.9** | **21.4%** | **0.83** |
| Top-down (daily × recent hour shares) | 31.3 | 21.7% | 0.84 |
| Seasonal naive (t − 168 h) | 37.2 | 25.8% | 1.00 |

Reconciliation costs almost no accuracy (30.9 vs 30.8) and makes the two deliverables agree.

![](../figures/fig7_forecast_hourly.png){width=64%}
