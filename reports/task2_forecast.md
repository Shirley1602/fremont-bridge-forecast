---
title: "Task 2: 7-day forecast, 1–7 December 2026"
subtitle: "Input: Total column only · trained on 1 Jan 2023 – 30 Nov 2026 · validated on 52 weeks"
---

## Forecast

| | Tue 1 | Wed 2 | Thu 3 | Fri 4 | Sat 5 | Sun 6 | Mon 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Forecast** | **3,013** | **2,797** | **2,684** | **2,047** | **1,418** | **1,315** | **2,213** |
| 80% interval | 2,090–3,525 | 1,820–3,882 | 1,929–3,243 | 1,244–2,878 | 1,033–2,181 | 925–1,851 | 1,554–3,189 |
| Seasonal naive | 2,417 | 1,577 | **765** | **1,047** | 1,987 | 1,202 | 1,777 |

**The baseline trap:** "same weekday last week" copies **Thanksgiving week** into an ordinary week, for example 765 on Thursday 3 December. The model is built to avoid this.

![](../figures/fig5_forecast_daily.png){width=58%}

## Method

- **Direct multi-step forecasting.** Every feature is lagged at least 7 days, so one model predicts all 7 days with no recursion and **no data leakage** (a unit test checks this).
- **Features.** Day of week, **Fourier terms** (yearly seasonality), US holidays (major/minor, plus the days before and after), **lags** of the same weekday 1–4 weeks back, and 7- and 28-day rolling means.
- **Holiday-cleaned lags.** Lags that fall on or next to a holiday are replaced by the median of the clean lags, which removes the Thanksgiving distortion.
- **Level-normalised log target.** The model predicts log(count) minus the 28-day level: holiday effects are multiplicative, and the level carries the **+22% growth**. This cut the forecast bias from −8% to about 0.
- **Models.** **Ridge** (L2-regularised linear model) and **HistGradientBoosting** (boosted trees), averaged into an **ensemble**.
- **Uncertainty.** **Empirical 80% intervals** from the 10th–90th percentiles of the backtest errors at each horizon.

## Evaluation: rolling-origin backtest

52 weekly origins (Dec 2025 – Nov 2026). Each time, the models were retrained on past data only and forecast the next 7 days: 364 test days in total.

| Model | MAE | RMSE | MAPE | vs naive |
|---|---:|---:|---:|---:|
| **Ensemble (submitted)** | **596** | **802** | **21.7%** | **−23%** |
| Ridge / Gradient boosting alone | 590 / 640 | 809 / 851 | 22.1% / 22.8% | −24% / −17% |
| SARIMA / Holt-Winters (`src/compare_classical.py`) | 624 / 637 | – | 23.5% / 24.1% | −19% / −18% |
| Seasonal naive (baseline) | 772 | 1,047 | 29.7% | – |

- **Better at every horizon** from 1 to 7 days. On the same week a year earlier (1–7 Dec 2025), MAPE was **11% against 27%** for the baseline.
- The intervals covered **92%** of actual values on held-out weeks, so they are slightly conservative.
- **Limitation:** rain causes the largest misses, but weather was out of scope. The model should be retrained weekly.

## Stretch: hourly forecast (168 hours)

MAE was **30.9 against 37.2 bikes/hour (−17%)** compared with the t − 168 h naive forecast. What changed:

- **Double seasonality.** Hour-of-day effects for workdays and days off, plus 168-hour lags.
- **MAE/WAPE instead of MAPE**, because night counts are near zero.
- **Reconciliation.** The hourly model supplies the shape of each day and the daily ensemble the total, so the 24 hours add up exactly.

*Code, figures and all results: `notebook.ipynb`, `outputs/`, `figures/fig5–7`.*
