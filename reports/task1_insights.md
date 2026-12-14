---
title: "Task 1: Data insights — Fremont Bridge bicycle counter"
subtitle: "Hourly counts, 1 Jan 2023 – 30 Nov 2026 · 34,320 hours · 4.06 million crossings"
---

## Key insights

1. **Cycling is growing fast.** Average daily crossings (Jan–Nov) rose from 2,589 in 2023 to 3,585 in 2026, and 2026 alone is **+22%** on 2025.
2. **It is a commuter bridge.** Weekdays average 3,212 crossings and weekends 2,051 (1.6×). Tuesday to Thursday are the busiest days, while Monday and Friday are lighter, which fits hybrid working. On weekdays there are two rush hours, at **8 am and 5 pm**, which together with the hours around them carry 43% of the day's traffic. Weekends have one gentle peak around 2 pm.
3. **Summer is about 3× busier than winter.** July averages 4,063 a day and December 1,408. Winter days are also less predictable, which points to rain, cold and darkness.
4. **Holidays cut traffic sharply.** Thanksgiving falls to about **25%** of a normal Thursday. Holidays when offices stay open (Columbus Day, Veterans Day) look like normal days. The busiest day in the window was a **Seattle World Cup match day** (6 July 2026, 6,755 crossings).
5. **The counter changed on 1 July 2025.** The east sidewalk's share jumped from about 37% to 72% overnight, while the total stayed the same. People don't switch sides in one night, so this is most likely an equipment change. **So I used only the Total column.**

![](../figures/fig2_month_by_year.png){width=60%}

![](../figures/fig8_sidewalk_break.png){width=60%}

## How I treated missing and bad values, and why

| Problem found | Hours | What I did | Why |
|---|---|---|---|
| Blank values | 15 | Filled (see below) | The sensor didn't report |
| Zeros for 5 days (13–17 Nov 2026) | 133 | Treated as missing, then filled | Zero bikes during weekday rush hours is impossible, so the sensor was off |
| 9 Jul 2025 is an exact copy of 2 Jul 2025 | 24 | Removed the copy, then filled | Real traffic never repeats 24 hours exactly |
| Counts ≥ 1,000 stored as text ("1,071") | 4 (all in 2019) | Parsed correctly | A plain `read_csv` turns them into NaN without warning |
| Missing or duplicated timestamps | 0 | Checked against a full hourly grid | Confirms no hidden gaps |

**How gaps were filled (172 hours, 0.5% of the data):**

- **Short gaps (≤ 3 hours):** a straight line between the hours before and after, because traffic changes smoothly from hour to hour.
- **Long gaps:** the **median of the same weekday and hour** over the 4 weeks before and after. This keeps the rush-hour pattern, and the median is not thrown off by one unusual day.

I did **not** fill gaps with zero or with the overall average, because both would distort the daily totals and the rush-hour shape. Every filled hour is flagged in `outputs/hourly_clean.csv.gz`.
