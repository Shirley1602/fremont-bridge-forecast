"""Task 1: exploratory analysis and insight figures."""
from __future__ import annotations

import json

import holidays
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotstyle import GREY, SERIES, save, setup


def us_holidays(years):
    return holidays.US(years=years, observed=True)


def run(h: pd.DataFrame, d: pd.DataFrame, quality: dict, fig_dir: str, out_dir: str) -> dict:
    setup()
    s: dict = {"quality": quality}
    hol = us_holidays(range(2022, 2028))
    d = d.copy()
    d["year"] = d.index.year
    d["month"] = d.index.month
    d["dow"] = d.index.dayofweek
    d["is_hol"] = [x.date() in hol for x in d.index]
    d["weekend"] = d.dow >= 5

    s["days"] = int(len(d))
    s["days_with_any_imputed_hour"] = int((d.imputed_hours > 0).sum())
    s["days_with_6plus_imputed_hours"] = int((d.imputed_hours >= 6).sum())

    # --- Volume and trend (Jan-Nov for like-for-like across years)
    jn = d[d.month <= 11]
    yearly = jn.groupby("year").Total.agg(["mean", "sum"])
    s["avg_daily_jan_nov_by_year"] = {int(k): round(v) for k, v in yearly["mean"].items()}
    yr = yearly["mean"]
    s["yoy_change_pct"] = {
        int(y): round(100 * (yr[y] / yr[y - 1] - 1), 1) for y in yr.index if y - 1 in yr.index
    }
    s["total_crossings_window"] = int(d.Total.sum())

    # --- Weekly pattern
    wd = d[~d.weekend & ~d.is_hol].Total.mean()
    we = d[d.weekend].Total.mean()
    s["avg_weekday"] = round(wd)
    s["avg_weekend"] = round(we)
    s["weekday_to_weekend_ratio"] = round(wd / we, 2)
    s["avg_by_dow"] = {
        n: round(v)
        for n, v in zip(
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            d[~d.is_hol].groupby("dow").Total.mean(),
        )
    }

    # --- Seasonality
    mon = d.groupby("month").Total.mean()
    s["avg_by_month"] = {int(k): round(v) for k, v in mon.items()}
    s["peak_month"] = int(mon.idxmax())
    s["low_month"] = int(mon.idxmin())
    s["peak_to_low_month_ratio"] = round(mon.max() / mon.min(), 2)
    dec_wd = d[(d.month == 12) & ~d.weekend & ~d.is_hol].Total
    s["avg_december_weekday"] = round(dec_wd.mean()) if len(dec_wd) else None

    # --- Volatility: coefficient of variation of weekday totals by month
    cv = d[~d.weekend & ~d.is_hol].groupby("month").Total.agg(lambda x: x.std() / x.mean())
    s["weekday_cv_by_month"] = {int(k): round(v, 2) for k, v in cv.items()}

    # --- Hourly shape
    hh = h.copy()
    hh["hour"] = hh.index.hour
    hh["weekend"] = hh.index.dayofweek >= 5
    hh["is_hol"] = [x.date() in hol for x in hh.index.normalize()]
    wdh = hh[~hh.weekend & ~hh.is_hol]
    prof_wd = wdh.groupby("hour").Total.mean()
    prof_we = hh[hh.weekend].groupby("hour").Total.mean()
    s["weekday_peak_hours"] = [int(x) for x in prof_wd.nlargest(2).index]
    s["weekend_peak_hour"] = int(prof_we.idxmax())
    s["share_weekday_traffic_in_7_9_and_16_18"] = round(
        prof_wd.loc[[7, 8, 16, 17]].sum() / prof_wd.sum(), 3
    )
    s["share_weekday_traffic_7_to_9am"] = round(prof_wd.loc[[7, 8]].sum() / prof_wd.sum(), 3)

    # --- Direction: East vs West sidewalks
    have_sides = h.East.notna().mean() > 0.5
    if have_sides:
        pre_brk = wdh[wdh.index < "2025-07-01"]  # before the 1 Jul 2025 sidewalk break
        e = pre_brk.groupby("hour").East.mean()
        w = pre_brk.groupby("hour").West.mean()
        s["east_share_7_9am"] = round(e.loc[[7, 8]].sum() / (e + w).loc[[7, 8]].sum(), 3)
        s["east_share_4_6pm"] = round(e.loc[[16, 17]].sum() / (e + w).loc[[16, 17]].sum(), 3)
        s["east_share_overall"] = round(h.East.sum() / (h.East.sum() + h.West.sum()), 3)

    # --- Holidays
    hol_rows = d[d.is_hol & ~d.weekend]
    ratios = []
    for dt, row in hol_rows.iterrows():
        ref = d.loc[
            [dt - pd.Timedelta(days=7), dt + pd.Timedelta(days=7)], "Total"
        ].dropna() if (dt - pd.Timedelta(days=7)) in d.index and (dt + pd.Timedelta(days=7)) in d.index else pd.Series(dtype=float)
        if len(ref):
            ratios.append((dt.date().isoformat(), hol.get(dt.date()), round(row.Total / ref.mean(), 2)))
    s["holiday_vs_same_weekday_neighbours"] = ratios
    if ratios:
        s["median_weekday_holiday_ratio"] = round(float(np.median([r[2] for r in ratios])), 2)
    tg = [r for r in ratios if "Thanksgiving" in str(r[1])]
    s["thanksgiving_ratios"] = tg
    # Friday after Thanksgiving
    fri = []
    for r in tg:
        f = pd.Timestamp(r[0]) + pd.Timedelta(days=1)
        if f in d.index and f + pd.Timedelta(days=7) in d.index:
            ref = (d.Total[f - pd.Timedelta(days=7)] + d.Total[f + pd.Timedelta(days=7)]) / 2
            fri.append((f.date().isoformat(), round(d.Total[f] / ref, 2)))
    s["black_friday_ratios"] = fri

    # --- 2026 FIFA World Cup match days in Seattle (Lumen Field)
    wc = ["2026-06-15", "2026-06-19", "2026-06-24", "2026-06-26", "2026-07-01", "2026-07-06"]
    wcr = []
    for x in wc:
        t = pd.Timestamp(x)
        ref = d.Total.reindex([t - pd.Timedelta(days=7), t + pd.Timedelta(days=7)]).mean()
        wcr.append((x, t.day_name()[:3], int(d.Total[t]), round(d.Total[t] / ref, 2)))
    s["world_cup_match_days"] = wcr
    s["world_cup_median_ratio"] = round(float(np.median([r[3] for r in wcr])), 2)
    top10 = d.Total.nlargest(10).index
    s["world_cup_days_in_top10"] = int(sum(str(t.date()) in wc for t in top10))

    # --- Growth: is 2026 a step or a gradual climb? month-on-same-month-last-year
    mm = d.Total.resample("MS").mean()
    yoy_m = (mm / mm.shift(12) - 1) * 100
    s["yoy_by_month_2025_2026"] = {str(k.date())[:7]: round(v, 1) for k, v in yoy_m["2025-01":].items()}
    if have_sides:
        ss = h[["East", "West"]].resample("YS").sum()
        s["yearly_side_totals"] = {int(k.year): [int(a), int(b)] for k, (a, b) in ss.iterrows()}

    # --- Extremes
    s["top5_days"] = [(i.date().isoformat(), int(v)) for i, v in d.Total.nlargest(5).items()]
    low = d[~d.weekend & ~d.is_hol].Total.nsmallest(5)
    s["lowest5_non_holiday_weekdays"] = [(i.date().isoformat(), int(v)) for i, v in low.items()]

    # --- Autocorrelation (why a weekly baseline is strong)
    s["acf_daily_lag1"] = round(d.Total.autocorr(1), 3)
    s["acf_daily_lag7"] = round(d.Total.autocorr(7), 3)

    # ---------------- Figures ----------------
    # Fig 1: daily series + 28-day mean
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(d.index, d.Total, color=GREY, lw=0.6, alpha=0.7, label="Daily total")
    ax.plot(d.index, d.Total.rolling(28, center=True).mean(), color=SERIES[0], lw=2, label="28-day average")
    imp = d[d.imputed_hours >= 6]
    if len(imp):
        ax.scatter(imp.index, imp.Total, s=10, color=SERIES[1], zorder=3, label="Day with 6+ imputed hours")
    wcd = pd.to_datetime(["2026-06-15", "2026-06-19", "2026-06-24", "2026-06-26", "2026-07-01", "2026-07-06"])
    ax.scatter(wcd, d.Total.reindex(wcd), s=14, marker="^", color=SERIES[4], zorder=4, label="World Cup match day (Seattle)")
    ax.set_title("Daily bicycle crossings, Jan 2023 – Nov 2026")
    ax.set_ylabel("Crossings per day")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, f"{fig_dir}/fig1_daily_series.png")

    # Fig 2: monthly average by year
    fig, ax = plt.subplots(figsize=(8, 3))
    my = d.groupby(["year", "month"]).Total.mean().unstack(0)
    for i, y in enumerate(my.columns):
        ax.plot(my.index, my[y], marker="o", ms=4, color=SERIES[i % len(SERIES)], label=str(y))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Average daily crossings by month, one line per year")
    ax.set_ylabel("Crossings per day")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    save(fig, f"{fig_dir}/fig2_month_by_year.png")

    # Fig 3: hourly profile weekday vs weekend (+ sidewalks)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=False)
    ax = axes[0]
    ax.plot(prof_wd.index, prof_wd, color=SERIES[0], label="Weekday")
    ax.plot(prof_we.index, prof_we, color=SERIES[1], label="Weekend")
    ax.set_title("Average crossings by hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Crossings per hour")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    ax = axes[1]
    if have_sides:
        ax.plot(e.index, e, color=SERIES[2], label="East sidewalk")
        ax.plot(w.index, w, color=SERIES[3], label="West sidewalk")
        ax.set_title("Weekdays: east vs west (2023 – Jun 2025)")
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
        ax.legend(fontsize=8)
    save(fig, f"{fig_dir}/fig3_hourly_profile.png")

    # Fig 4: day of week distribution
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    data = [d[(d.dow == k) & ~d.is_hol].Total.values for k in range(7)]
    bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#1f1f1f"), flierprops=dict(markersize=2, markeredgecolor=GREY))
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(SERIES[0] if i < 5 else SERIES[1])
        b.set_alpha(0.55)
        b.set_edgecolor("#ffffff")
    ax.set_title("Daily crossings by weekday (holidays excluded)")
    ax.set_ylabel("Crossings per day")
    save(fig, f"{fig_dir}/fig4_dow_box.png")

    # Fig 8: sidewalk split break
    if have_sides:
        ww = h[["East", "West"]].resample("W").sum()
        sh = ww.East / (ww.East + ww.West)
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.plot(sh.index, sh * 100, color=SERIES[2], lw=1.6)
        ax.axvline(pd.Timestamp("2025-07-01"), color=GREY, ls="--", lw=1)
        ax.annotate("1 Jul 2025: east share jumps\n~35% → ~70% overnight", (pd.Timestamp("2025-07-01"), 20),
                    xytext=(8, 0), textcoords="offset points", fontsize=8, color="#5c5c5c", va="center")
        ax.set_ylim(0, 100)
        ax.set_title("East sidewalk share of weekly crossings")
        ax.set_ylabel("% of total")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        save(fig, f"{fig_dir}/fig8_sidewalk_break.png")
        pre = h["2025-04-01":"2025-06-30"]; post = h["2025-07-01":"2025-09-30"]
        s["east_share_q2_2025"] = round(pre.East.sum() / (pre.East.sum() + pre.West.sum()), 3)
        s["east_share_q3_2025"] = round(post.East.sum() / (post.East.sum() + post.West.sum()), 3)

    with open(f"{out_dir}/eda_stats.json", "w") as f:
        json.dump(s, f, indent=2, default=str)
    return s
