"""Task 2: 7-day forecasts of daily (and, as a stretch, hourly) crossings.

Only the Total series is used. Calendar information (weekday, day of year,
US public holidays) is derived from the timestamp, not from other columns.

Design choice: *direct* multi-step forecasting. Every feature is a lag of at
least 7 days (or 168 hours), so the same model forecasts all 7 days ahead in
one pass with no recursive feeding of its own predictions.
"""
from __future__ import annotations

import json

import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plotstyle import GREY, SERIES, save, setup

HOL = holidays.US(years=range(2022, 2028), observed=True)
MAJOR = ("New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas")
FC_START = pd.Timestamp("2026-12-01")
FC_DAYS = pd.date_range(FC_START, periods=7, freq="D")


# --------------------------------------------------------------------- daily
def calendar_feats(idx: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=idx)
    dates = idx.normalize()
    f["dow"] = idx.dayofweek
    for k in range(7):
        f[f"dow_{k}"] = (f.dow == k).astype(int)
    doy = idx.dayofyear.values
    for k in (1, 2):
        f[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        f[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    f["holiday"] = [int(x.date() in HOL) for x in dates]
    # Holidays where most people are off work; others (Columbus, Veterans...) barely move traffic
    f["major_holiday"] = [int(any(k in str(HOL.get(x.date(), "")) for k in MAJOR)) for x in dates]
    f["hol_prev"] = [int((x - pd.Timedelta(days=1)).date() in HOL) for x in dates]  # e.g. Black Friday
    f["hol_next"] = [int((x + pd.Timedelta(days=1)).date() in HOL) for x in dates]
    # Winter holiday period (Christmas to New Year) behaves like a long weekend
    f["xmas_week"] = (((idx.month == 12) & (idx.day >= 24)) | ((idx.month == 1) & (idx.day <= 2))).astype(int)
    f["t"] = (idx - pd.Timestamp("2023-01-01")).days / 365.25
    return f.drop(columns="dow")


def daily_features(y: pd.Series, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Features for target dates `idx` using only values >= 7 days earlier."""
    ly = np.log1p(y)
    f = calendar_feats(idx)
    # Holiday-cleaned lags: if the lagged day was a holiday or the day before/after one
    # (e.g. Black Friday), it says nothing about a normal week, so it is masked and
    # replaced by the median of the clean same-weekday lags.
    def odd(dt):
        return any((dt + pd.Timedelta(days=k)).date() in HOL for k in (-1, 0, 1))
    get = lambda lag: ly.reindex(idx - pd.Timedelta(days=lag)).values
    lagm = {}
    for lag in (7, 14, 21, 28):
        v = get(lag).copy()
        mask = np.array([odd(x - pd.Timedelta(days=lag)) for x in idx])
        v[mask] = np.nan
        lagm[lag] = v
    med = np.nanmedian(np.c_[lagm[7], lagm[14], lagm[21], lagm[28]], axis=1)
    raw_med = np.nanmedian(np.c_[get(7), get(14), get(21), get(28)], axis=1)
    med = np.where(np.isnan(med), raw_med, med)
    for lag in (7, 14, 21, 28):
        f[f"lag{lag}"] = np.where(np.isnan(lagm[lag]), med, lagm[lag])
    f["med4w"] = med
    # level of the most recent complete week ending 7 days before target
    roll7 = ly.rolling(7).mean()
    f["week_level"] = roll7.reindex(idx - pd.Timedelta(days=7)).values
    roll28 = ly.rolling(28).mean()
    f["month_level"] = roll28.reindex(idx - pd.Timedelta(days=7)).values
    hol_lag7 = [int(odd(x - pd.Timedelta(days=7))) for x in idx]
    f["lag7_was_holiday"] = hol_lag7
    # Express lags relative to the recent 28-day level, so the model learns *shape*
    # (weekday, season, holiday effects) and the level carries the trend. This keeps
    # the model honest when demand grows fast (2026 is ~20% above 2025).
    for c in ("lag7", "lag14", "lag21", "lag28", "med4w", "week_level"):
        f[c] = f[c] - f["month_level"]
    return f


def daily_models():
    return {
        "Ridge (log)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient boosting (log)": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, random_state=0),
    }


def fit_predict_daily(y: pd.Series, origin: pd.Timestamp, horizon_idx: pd.DatetimeIndex) -> dict:
    """Train on targets up to `origin` and forecast `horizon_idx`. Returns dict of model -> forecast."""
    hist = y[:origin]
    tr_idx = hist.index[hist.index >= hist.index[0] + pd.Timedelta(days=35)]
    X = daily_features(hist, tr_idx)
    ytr = np.log1p(hist.reindex(tr_idx)).values - X["month_level"].values
    Xf = daily_features(hist, horizon_idx)
    out = {}
    out["Seasonal naive (t-7)"] = hist.reindex(horizon_idx - pd.Timedelta(days=7)).values
    out["Median of last 4 same weekdays"] = np.expm1(Xf["med4w"].values + Xf["month_level"].values)
    preds = []
    for name, m in daily_models().items():
        m.fit(X.drop(columns="month_level"), ytr)
        p = np.expm1(m.predict(Xf.drop(columns="month_level")) + Xf["month_level"].values)
        out[name] = p
        preds.append(p)
    out["Ensemble (Ridge + GB)"] = np.mean(preds, axis=0)
    return out


def metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    e = p - a
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE_%": float(100 * np.mean(np.abs(e) / a)),
        "Bias": float(np.mean(e)),
    }


def backtest_daily(y: pd.Series, origins) -> pd.DataFrame:
    rows = []
    for o in origins:
        hidx = pd.date_range(o + pd.Timedelta(days=1), periods=7, freq="D")
        if hidx[-1] > y.index[-1]:
            continue
        fc = fit_predict_daily(y, o, hidx)
        for name, p in fc.items():
            for k, (dt, v) in enumerate(zip(hidx, p), start=1):
                rows.append({"origin": o, "date": dt, "h": k, "model": name, "pred": v, "actual": y[dt]})
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame, base="Seasonal naive (t-7)") -> pd.DataFrame:
    res = []
    for name, g in bt.groupby("model", sort=False):
        m = metrics(g.actual, g.pred)
        res.append({"model": name, **m})
    t = pd.DataFrame(res).set_index("model")
    t["MAE vs naive"] = t.MAE / t.loc[base, "MAE"]
    return t.sort_values("MAE")


# --------------------------------------------------------------------- hourly
def hourly_features(y: pd.Series, idx: pd.DatetimeIndex) -> pd.DataFrame:
    ly = np.log1p(y)
    f = calendar_feats(idx.normalize())
    f.index = idx
    f["hour"] = idx.hour
    wk = (idx.dayofweek >= 5) | (f.holiday.values == 1)
    f["hour_offday"] = np.where(wk, idx.hour, -1)
    f["hour_workday"] = np.where(~wk, idx.hour, -1)
    get = lambda lag: ly.reindex(idx - pd.Timedelta(hours=lag)).values
    for k in (1, 2, 3, 4):
        f[f"lag{168*k}"] = get(168 * k)
    f["med4w"] = np.nanmedian(np.c_[f.lag168, f.lag336, f.lag504, f.lag672], axis=1)
    daily = ly.rolling(24 * 7).mean()
    f["week_level"] = daily.reindex(idx - pd.Timedelta(hours=168)).values
    f["sunlight_proxy"] = np.cos(2 * np.pi * (idx.dayofyear - 172) / 365.25)  # longest day ~21 Jun
    return f.drop(columns=[c for c in f.columns if c.startswith("dow_")]).assign(dow=idx.dayofweek)


def hour_shares(yh: pd.Series, origin_end: pd.Timestamp, target_days: pd.DatetimeIndex) -> np.ndarray:
    """Hour-of-day shares for each target day: mean share over the last 4 same-weekday
    non-holiday days (holiday targets use the last 4 Sundays)."""
    out = []
    dd = yh[:origin_end]
    for day in target_days:
        is_hol = day.date() in HOL
        refdow = 6 if is_hol else day.dayofweek
        cand = [x for x in pd.date_range(dd.index[0].normalize(), origin_end.normalize() - pd.Timedelta(days=1), freq="D")
                if x.dayofweek == refdow and x.date() not in HOL][-4:]
        prof = np.mean([dd[c:c + pd.Timedelta(hours=23)].values / max(dd[c:c + pd.Timedelta(hours=23)].sum(), 1)
                        for c in cand], axis=0)
        out.append(prof / prof.sum())
    return np.concatenate(out)


def fit_predict_hourly(yh: pd.Series, origin_end: pd.Timestamp, hidx: pd.DatetimeIndex, daily_fc: np.ndarray) -> dict:
    hist = yh[:origin_end]
    tr_idx = hist.index[hist.index >= hist.index[0] + pd.Timedelta(hours=672)]
    X = hourly_features(hist, tr_idx)
    ytr = np.log1p(hist.reindex(tr_idx))
    Xf = hourly_features(hist, hidx)
    out = {"Seasonal naive (t-168h)": hist.reindex(hidx - pd.Timedelta(hours=168)).values}
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                      min_samples_leaf=40, l2_regularization=1.0, random_state=0,
                                      categorical_features=[list(X.columns).index("dow")])
    m.fit(X, ytr)
    direct = np.clip(np.expm1(m.predict(Xf)), 0, None)
    out["Direct hourly GB"] = direct
    days = hidx.normalize().unique()
    shares = hour_shares(yh, origin_end, days)
    td = np.repeat(daily_fc, 24) * shares
    out["Top-down (daily ensemble x hour shares)"] = td
    # Reconciled: direct-hourly shape, rescaled so each day sums to the daily forecast
    dsum = pd.Series(direct, index=hidx).groupby(hidx.normalize()).transform("sum").values
    out["Reconciled (direct shape x daily total)"] = direct * np.repeat(daily_fc, 24) / dsum
    return out


def backtest_hourly(yh: pd.Series, yd: pd.Series, origins) -> pd.DataFrame:
    rows = []
    for o in origins:
        hidx = pd.date_range(o + pd.Timedelta(days=1), periods=168, freq="h")
        if hidx[-1] > yh.index[-1]:
            continue
        days = pd.date_range(o + pd.Timedelta(days=1), periods=7, freq="D")
        dfc = fit_predict_daily(yd, o, days)["Ensemble (Ridge + GB)"]
        fc = fit_predict_hourly(yh, o + pd.Timedelta(hours=23), hidx, dfc)
        for name, p in fc.items():
            rows.append(pd.DataFrame({"origin": o, "date": hidx, "model": name, "pred": p, "actual": yh.reindex(hidx).values}))
    return pd.concat(rows, ignore_index=True)


def summarise_hourly(bt: pd.DataFrame) -> pd.DataFrame:
    res = []
    for name, g in bt.groupby("model", sort=False):
        e = g.pred - g.actual
        res.append({"model": name, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                    "WAPE_%": 100 * e.abs().sum() / g.actual.sum()})
    t = pd.DataFrame(res).set_index("model")
    t["MAE vs naive"] = t.MAE / t.loc["Seasonal naive (t-168h)", "MAE"]
    return t.sort_values("MAE")


# --------------------------------------------------------------------- run
def run(h: pd.DataFrame, d: pd.DataFrame, fig_dir: str, out_dir: str, do_hourly: bool = True) -> dict:
    setup()
    res: dict = {}
    y = d.Total.astype(float)
    last = y.index[-1]
    # Weekly origins over the final 52 weeks -> each season is tested once
    origins = pd.date_range(last - pd.Timedelta(days=7 * 52), last - pd.Timedelta(days=7), freq="7D")
    bt = backtest_daily(y, origins)
    bt.to_csv(f"{out_dir}/backtest_daily.csv", index=False)
    summ = summarise(bt)
    summ.round(3).to_csv(f"{out_dir}/backtest_daily_summary.csv")
    res["backtest_origins"] = [str(origins[0].date()), str(origins[-1].date()), int(len(origins))]
    res["daily_summary"] = summ.round(3).reset_index().to_dict(orient="records")

    # Excluding weeks that contain a holiday or follow one (where t-7 is a holiday)
    hol_flag = bt.date.apply(lambda x: x.date() in HOL or (x - pd.Timedelta(days=7)).date() in HOL)
    clean = bt[~bt.origin.isin(bt[hol_flag].origin.unique())]
    res["daily_summary_no_holiday_weeks"] = summarise(clean).round(3).reset_index().to_dict(orient="records")
    holw = bt[bt.origin.isin(bt[hol_flag].origin.unique())]
    res["daily_summary_holiday_weeks"] = summarise(holw).round(3).reset_index().to_dict(orient="records")
    res["n_holiday_weeks"] = int(holw.origin.nunique())

    # MAE by horizon for the best model and naive
    # Ridge and the ensemble tie on MAE; the ensemble wins RMSE and MAPE and is less
    # sensitive to any one model being wrong, so it is the submitted model.
    best = "Ensemble (Ridge + GB)"
    byh = bt[bt.model.isin([best, "Seasonal naive (t-7)"])].assign(ae=lambda x: (x.pred - x.actual).abs())
    res["mae_by_horizon"] = {m: {int(k): float(v) for k, v in s.items()} for m, s in byh.groupby(["model", "h"]).ae.mean().round(0).unstack(0).items()}
    res["best_model"] = best

    # Same calendar week in earlier years (Dec 1-7), a direct analogue of the task
    analog = []
    for yr in (2023, 2024, 2025):
        o = pd.Timestamp(f"{yr}-11-30")
        hidx = pd.date_range(o + pd.Timedelta(days=1), periods=7, freq="D")
        fc = fit_predict_daily(y, o, hidx)
        for name in ("Seasonal naive (t-7)", best):
            m = metrics(y[hidx], fc[name])
            analog.append({"year": yr, "model": name, "MAPE_%": round(m["MAPE_%"], 1), "MAE": round(m["MAE"])})
    res["dec_week_analogues"] = analog

    # Prediction intervals from backtest log-errors of the best model, by horizon
    b = bt[bt.model == best].copy()
    b["lr"] = np.log(b.actual / b.pred)
    q = b.groupby("h").lr.quantile([0.1, 0.9]).unstack()
    # Honest coverage check: intervals built on the first 26 weeks, tested on the last 26
    mid = b.origin.sort_values().unique()[len(b.origin.unique()) // 2]
    q1 = b[b.origin < mid].groupby("h").lr.quantile([0.1, 0.9]).unstack()
    t2 = b[b.origin >= mid].join(q1, on="h")
    res["interval_80_coverage_out_of_sample"] = round(float(((t2.lr >= t2[0.1]) & (t2.lr <= t2[0.9])).mean()), 3)
    res["residual_log_skew"] = round(float(b.lr.skew()), 2)
    res["share_big_misses_overforecast"] = round(float((b[b.lr.abs() > 0.3].lr < 0).mean()), 2)

    # Final forecast
    fc = fit_predict_daily(y, last, FC_DAYS)
    out = pd.DataFrame({"date": FC_DAYS.date, "weekday": FC_DAYS.day_name()})
    for name, p in fc.items():
        out[name] = np.round(p).astype(int)
    out["final_forecast"] = np.round(fc[best]).astype(int)
    out["p10"] = np.round(fc[best] * np.exp(q[0.1].values)).astype(int)
    out["p90"] = np.round(fc[best] * np.exp(q[0.9].values)).astype(int)
    out["baseline_source_date"] = (FC_DAYS - pd.Timedelta(days=7)).date
    out["baseline_source_is_holiday"] = [(x - pd.Timedelta(days=7)).date() in HOL or
                                         (x - pd.Timedelta(days=8)).date() in HOL for x in FC_DAYS]
    out.to_csv(f"{out_dir}/forecast_daily_2026-12-01_to_07.csv", index=False)
    res["forecast_daily"] = out.to_dict(orient="records")

    # Feature effects (Ridge coefficients on standardised features) for explanation
    hist = y
    tr_idx = hist.index[hist.index >= hist.index[0] + pd.Timedelta(days=35)]
    X = daily_features(hist, tr_idx)
    X = X.drop(columns="month_level").assign(_lvl=X["month_level"])
    rm = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
        X.drop(columns="_lvl"), np.log1p(hist.reindex(tr_idx)).values - X["_lvl"].values)
    X = X.drop(columns="_lvl")
    coef = pd.Series(rm[-1].coef_, index=X.columns).sort_values(key=np.abs, ascending=False)
    res["ridge_top_coefs"] = coef.head(10).round(3).to_dict()

    # --- Figures
    fig, ax = plt.subplots(figsize=(8, 3))
    ctx = y[last - pd.Timedelta(days=41):]
    ax.plot(ctx.index, ctx.values, color=GREY, lw=1.5, marker="o", ms=3, label="Actual (Oct 20 – Nov 30)")
    ax.fill_between(FC_DAYS, out.p10, out.p90, color=SERIES[0], alpha=0.15, lw=0, label="80% interval")
    ax.plot(FC_DAYS, out.final_forecast, color=SERIES[0], marker="o", ms=4, label=f"Forecast: {best}")
    ax.plot(FC_DAYS, out["Seasonal naive (t-7)"], color=SERIES[1], marker="s", ms=4, ls="--", lw=1.5,
            label="Seasonal naive (t-7)")
    tg = [dt for dt in ctx.index if "Thanksgiving" in str(HOL.get(dt.date(), ""))]
    for t in tg:
        ax.annotate(HOL.get(t.date()).replace(" Day", ""), (t, ctx[t]), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=7, color="#5c5c5c")
    ax.set_ylim(0, 5600)
    ax.set_title("7-day forecast, 1–7 December 2026")
    ax.set_ylabel("Crossings per day")
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    save(fig, f"{fig_dir}/fig5_forecast_daily.png")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for i, (name, col) in enumerate([("Seasonal naive (t-7)", SERIES[1]), (best, SERIES[0])]):
        v = res["mae_by_horizon"][name]
        ax.plot(list(v.keys()), list(v.values()), marker="o", ms=4, color=col, label=name)
    ax.set_title("Backtest error by days ahead")
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("MAE (crossings/day)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.5)
    save(fig, f"{fig_dir}/fig6_mae_by_horizon.png")

    # --- Hourly stretch
    if do_hourly:
        yh = h.Total.astype(float)
        horig = origins[::2]  # 26 fortnightly origins over the last year
        bth = backtest_hourly(yh, y, horig)
        bth.to_csv(f"{out_dir}/backtest_hourly.csv.gz", index=False)
        sh = summarise_hourly(bth)
        sh.round(3).to_csv(f"{out_dir}/backtest_hourly_summary.csv")
        res["hourly_summary"] = sh.round(3).reset_index().to_dict(orient="records")
        res["hourly_origins"] = int(len(horig))
        hidx = pd.date_range(FC_START, periods=168, freq="h")
        fch = fit_predict_hourly(yh, yh.index[-1], hidx, fc["Ensemble (Ridge + GB)"])
        # Submit the reconciled forecast: almost as accurate as the direct model, and its
        # 24 hours add up exactly to the daily forecast, so the two deliverables agree.
        hbest = "Reconciled (direct shape x daily total)"
        ho = pd.DataFrame({"datetime": hidx})
        for name, p in fch.items():
            ho[name] = np.round(p).astype(int)
        ho["final_forecast"] = np.round(fch[hbest]).astype(int)
        ho.to_csv(f"{out_dir}/forecast_hourly_2026-12-01_to_07.csv", index=False)
        res["hourly_best"] = hbest
        res["hourly_daily_sums"] = {str(k): int(v) for k, v in ho.groupby(ho.datetime.dt.date).final_forecast.sum().items()}

        fig, ax = plt.subplots(figsize=(8, 2.8))
        ctx = yh[yh.index[-1] - pd.Timedelta(hours=167):]
        ax.plot(ctx.index, ctx.values, color=GREY, lw=1.2, label="Actual, 24–30 Nov (Thanksgiving week)")
        ax.plot(hidx, ho.final_forecast, color=SERIES[0], lw=1.4, label="Forecast (reconciled to daily total)")
        ax.plot(hidx, ho["Seasonal naive (t-168h)"], color=SERIES[1], lw=1, ls="--", label="Seasonal naive (t-168h)")
        ax.set_ylim(0, 470)
        ax.set_title("Hourly forecast, 1–7 December 2026")
        ax.set_ylabel("Crossings per hour")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.legend(fontsize=7.5, loc="upper left", ncol=3)
        save(fig, f"{fig_dir}/fig7_forecast_hourly.png")

    with open(f"{out_dir}/forecast_results.json", "w") as f:
        json.dump(res, f, indent=2, default=str)
    return res
