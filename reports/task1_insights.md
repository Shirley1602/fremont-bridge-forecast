---
title: "Fremont Bridge bicycle counter — data insights (Task 1)"
subtitle: "Hourly counts, 1 January 2023 – 30 November 2026 · 34,320 hours · 4.06 million crossings"
---

## Five insights

**1. Ridership is growing fast, and the growth is speeding up.** Average daily crossings (Jan–Nov, so every year is compared on the same months) went from 2,589 in 2023 to 2,657 in 2024 (+2.6%), 2,939 in 2025 (+10.6%) and 3,585 in 2026 (**+22.0%**). Since July 2026, every month has been 21–34% above the same month a year earlier. A model that assumes a stable level will under-forecast, so my forecast treats the recent level as an input (Task 2).

![](../figures/fig2_month_by_year.png){width=88%}

**2. This is a commuter bridge.** Weekdays average 3,212 crossings, against 2,051 at weekends (1.57×). Tuesday to Thursday are the busiest days (≈3,450–3,510), while Monday (2,936) and Friday (2,699) are lighter, which fits hybrid working. On weekdays, **43% of all crossings happen in four hours** (7–9 am and 4–6 pm), with peaks at 8 am and 5 pm. Weekends have one gentle peak around 2 pm instead.

![](../figures/fig3_hourly_profile.png){width=88%}

**3. Season sets the level, and weather sets the noise.** July averages 4,063 crossings a day and December 1,408 (2.9×). Winter is also less predictable: the day-to-day coefficient of variation on weekdays is 0.20 in July but 0.33–0.39 from December to February. The dataset has no weather column, but this pattern, and the fact that the five lowest ordinary workdays all fall between December and February, points to rain, cold and darkness. This is the main error source for any forecast built on counts alone.

**4. Holidays and events are not alike.** Thanksgiving falls to **23–31%** of a normal Thursday, and the Friday after it to 51–84%. Holidays when most offices stay open (Columbus Day, Veterans Day) look like normal days (ratio 0.94–1.02), so I model "major" and "minor" holidays separately. The opposite effect also shows up: the six Seattle match days of the **2026 FIFA World Cup** averaged 1.25× the same weekday one week either side. **6 July 2026 (Round of 16) is the busiest day in the whole window (6,755).** This is an association, not proof, since one match day (26 June) was below normal.

**5. On 1 July 2025 the sidewalk split changed overnight.** The east sidewalk carried 36.6% of crossings in Apr–Jun 2025 and 72.3% in Jul–Sep 2025, and the change happened in one day. The total did not jump (July 2025 was only +4.6% on July 2024). Before the break, the west sidewalk carried 63% of the morning peak and 73% of the evening peak; afterwards the pattern flipped. Real behaviour does not reverse in one night, so this looks like an equipment or configuration change (for example a sensor recalibration, or the East and West labels being swapped). The dataset is now published as a "Combined Bicycle **and Scooter** Counter", which fits a change in what the sensor counts. **So the East and West columns cannot be compared across that date. I used only the Total, as the brief asks, and would confirm the change with Seattle DOT.**

![](../figures/fig8_sidewalk_break.png){width=88%}

## How I treated missing and bad values, and why

| Issue found | Count | Treatment | Why |
|---|---|---|---|
| Counts ≥ 1,000 stored as text with a comma ("1,071") | 4 hours in the full file (all in 2019, outside this window) | Parsed correctly anyway | A plain `read_csv` makes the whole column text and turns these peak hours into NaN without warning. The loader is safe if the window is extended |
| Blank values | 15 hours | Imputed (below) | Sensor did not report |
| Run of zeros, 13–17 Nov 2026 | 133 hours | Treated as missing, then imputed | A busy city bridge never has zero riders through daylight. Zero here means "sensor off", not "no cyclists" |
| Day copied from another day: 9 Jul 2025 repeats all 24 hourly values of 2 Jul 2025 | 24 hours | Kept the first, treated the copy as missing | Real traffic never repeats 24 values exactly. This is an export or copy error |
| Missing or duplicated timestamps | 0 | – | Checked against a complete hourly grid |

In total, **172 of 34,320 hours (0.5%) were imputed**, in 7 gaps, and every imputed hour is flagged in the output. Short gaps (≤ 3 h) use **linear interpolation**, because traffic changes smoothly from hour to hour. Longer gaps use the **median of the same weekday and hour over the surrounding ±4 weeks**, using observed values only. This keeps the commute peaks and the weekly shape, which interpolation across several days would flatten. Values are never filled with 0 or with the overall mean: both would bias the totals and the daily pattern. The forecast scores in Task 2 come from the same cleaned series, and the forecast week has no imputed target values.

![](../figures/fig1_daily_series.png){width=88%}

*All numbers can be reproduced with `python run_all.py` (`outputs/eda_stats.json`).*
