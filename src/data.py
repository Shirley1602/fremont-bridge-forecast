"""Load, clean and impute the Fremont Bridge hourly bicycle counts.

Steps
1. Read the City of Seattle CSV (column names differ between exports, so they
   are matched by keyword).
2. Keep 1 Jan 2023 00:00 to 30 Nov 2026 23:00.
3. Put every hour on a complete hourly grid. Daylight-saving changes create a
   duplicated hour (November) and a skipped hour (March); duplicates are summed,
   the skipped hour stays missing and is imputed like any other gap.
4. Repair Total from East + West where Total is missing but both sidewalks exist.
5. Flag suspicious data: hours where the counter reported zero for a long daytime
   run (sensor outage, not "no cyclists"), and extreme spikes.
6. Impute missing hours:
   - gaps of <= 3 hours: linear interpolation (traffic changes smoothly hour to hour)
   - longer gaps: seasonal profile = median of the same weekday-and-hour over the
     surrounding +/- 4 weeks (keeps the commute peaks and weekly shape)
   Every imputed hour is flagged so it can be reported and excluded from scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2023-01-01 00:00")
END = pd.Timestamp("2026-11-30 23:00")


def _find_col(cols, *keys, exclude=()):
    for c in cols:
        lc = c.lower()
        if all(k in lc for k in keys) and not any(e in lc for e in exclude):
            return c
    return None


def _num(col: pd.Series) -> pd.Series:
    """Counts above 999 are exported with a thousands separator ("1,071").
    A plain to_numeric would silently turn the busiest hours into NaN."""
    return pd.to_numeric(col.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = list(df.columns)
    date_c = _find_col(cols, "date") or cols[0]
    east_c = _find_col(cols, "east")
    west_c = _find_col(cols, "west")
    total_c = _find_col(cols, "total") or _find_col(
        cols, "fremont", exclude=("east", "west")
    )
    if total_c is None:  # last resort: the remaining numeric column
        rest = [c for c in cols if c not in (date_c, east_c, west_c)]
        total_c = rest[0]
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(df[date_c], format="mixed"),
            "Total": _num(df[total_c]),
            "East": _num(df[east_c]) if east_c else np.nan,
            "West": _num(df[west_c]) if west_c else np.nan,
        }
    )
    out.attrs["comma_values"] = int(df[total_c].astype(str).str.contains(",").sum())
    return out


def build_hourly(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a complete hourly frame plus a dict of data-quality counts."""
    q: dict = {}
    q["comma_formatted_values_in_full_file"] = int(getattr(raw, "attrs", {}).get("comma_values", 0))
    r = raw[(raw.Date >= START) & (raw.Date <= END)].copy()
    q["raw_rows_in_window"] = int(len(r))
    q["expected_hours"] = int(len(pd.date_range(START, END, freq="h")))

    dup = r.Date.duplicated(keep=False)
    q["duplicated_timestamp_rows"] = int(dup.sum())
    # DST fall-back hour appears twice: both rows are real counts, so sum them
    g = r.groupby("Date")[["Total", "East", "West"]].sum(min_count=1)

    idx = pd.date_range(START, END, freq="h")
    h = g.reindex(idx)
    h.index.name = "Date"
    q["missing_timestamps"] = int(len(idx.difference(g.index)))
    q["blank_total_values"] = int(g.Total.isna().sum())

    # Repair Total from the sidewalks where possible
    can_fix = h.Total.isna() & h.East.notna() & h.West.notna()
    h.loc[can_fix, "Total"] = h.loc[can_fix, "East"] + h.loc[can_fix, "West"]
    q["total_repaired_from_sidewalks"] = int(can_fix.sum())

    both = h.Total.notna() & h.East.notna() & h.West.notna()
    q["total_ne_east_plus_west"] = int(
        (both & ((h.East + h.West - h.Total).abs() > 0.5)).sum()
    )

    # Outage detection: >= 6 consecutive zero hours that include daytime (7-19h).
    # A real bridge in Seattle never has zero cyclists through a daytime block.
    z = (h.Total == 0).astype(int)
    run_id = (z.diff() != 0).cumsum()
    run_len = z.groupby(run_id).transform("sum")
    daytime = h.index.hour.isin(range(7, 20))
    run_has_day = pd.Series(daytime & (z == 1), index=h.index).groupby(run_id).transform("any")
    outage = (z == 1) & (run_len >= 6) & run_has_day
    q["outage_zero_hours_set_missing"] = int(outage.sum())
    h.loc[outage, "Total"] = np.nan

    # Copy-paste detection: a non-zero day whose 24 hourly counts exactly repeat an
    # earlier day. Real traffic never repeats 24 values exactly; keep the first copy.
    tot = h.Total
    days = tot.groupby(tot.index.normalize())
    seen, dup_days = {}, []
    for day, v in days:
        key = tuple(v.fillna(-1).values)
        if len(key) == 24 and sum(key) > 0:
            if key in seen:
                dup_days.append((str(seen[key].date()), str(day.date())))
            else:
                seen[key] = day
    q["duplicated_days"] = dup_days
    for _, later in dup_days:
        h.loc[later:pd.Timestamp(later) + pd.Timedelta(hours=23), ["Total", "East", "West"]] = np.nan

    # Spike detection: > 4x the 99.9th percentile of the same hour-of-week
    how = h.index.dayofweek * 24 + h.index.hour
    p999 = h.Total.groupby(how).transform(lambda s: s.quantile(0.999))
    spike = h.Total > 4 * p999.clip(lower=20)
    q["spike_hours_set_missing"] = int(spike.sum())
    h.loc[spike, "Total"] = np.nan

    h["is_imputed"] = h.Total.isna()
    q["hours_missing_before_imputation"] = int(h.is_imputed.sum())
    h["Total"] = impute(h["Total"])
    q["hours_missing_after_imputation"] = int(h.Total.isna().sum())

    # Gap length statistics for the report
    m = h.is_imputed.astype(int)
    rid = (m.diff() != 0).cumsum()
    lens = m.groupby(rid).sum()
    lens = lens[lens > 0]
    q["gap_count"] = int(len(lens))
    q["gaps_le_3h"] = int((lens <= 3).sum())
    q["gaps_gt_3h"] = int((lens > 3).sum())
    q["longest_gap_hours"] = int(lens.max()) if len(lens) else 0
    return h, q


def impute(s: pd.Series, short_gap: int = 3, weeks: int = 4) -> pd.Series:
    s = s.astype(float).copy()
    miss = s.isna()
    if not miss.any():
        return s
    rid = (miss != miss.shift()).cumsum()
    gap_len = miss.groupby(rid).transform("sum")

    # Short gaps: linear interpolation, only filling interior short gaps
    lin = s.interpolate(method="time", limit_area="inside")
    short = miss & (gap_len <= short_gap)
    s[short] = lin[short]

    # Long gaps: median of same weekday+hour in surrounding weeks (observed values only)
    still = s.isna()
    if still.any():
        lags = [k * 168 for k in range(-weeks, weeks + 1) if k != 0]
        obs = s.where(~miss)  # never borrow from imputed values
        stack = pd.concat([obs.shift(-l) for l in lags], axis=1)  # value at t+l
        prof = stack.median(axis=1, skipna=True)
        s[still] = prof[still]
    # Anything left (e.g. very long outage) -> hour-of-week median over all data
    if s.isna().any():
        how = s.index.dayofweek * 24 + s.index.hour
        s = s.fillna(s.groupby(how).transform("median"))
    return s.round()


def to_daily(h: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(
        {
            "Total": h.Total.resample("D").sum(),
            "imputed_hours": h.is_imputed.resample("D").sum().astype(int),
        }
    )
    d.index.name = "Date"
    return d
