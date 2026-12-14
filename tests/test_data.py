"""Unit tests for the data-cleaning rules. Run: python -m pytest -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import data  # noqa: E402
import forecast  # noqa: E402


def make_raw(hours=24 * 7 * 6, start="2024-03-04"):
    """Synthetic hourly series with a realistic daily commute shape."""
    idx = pd.date_range(start, periods=hours, freq="h")
    shape = 20 + 150 * np.exp(-((idx.hour - 8) ** 2) / 2) + 180 * np.exp(-((idx.hour - 17) ** 2) / 2)
    noise = np.random.default_rng(0).normal(1, 0.03, len(idx))  # real days never repeat exactly
    tot = np.round(shape * np.where(idx.dayofweek < 5, 1.0, 0.5) * noise).astype(float)
    east = np.floor(tot * 0.4)
    return pd.DataFrame({"Date": idx, "Total": tot, "East": east, "West": tot - east})


@pytest.fixture(autouse=True)
def window(monkeypatch):
    monkeypatch.setattr(data, "START", pd.Timestamp("2024-03-04 00:00"))
    monkeypatch.setattr(data, "END", pd.Timestamp("2024-03-04 00:00") + pd.Timedelta(hours=24 * 7 * 6 - 1))


def test_comma_thousands_are_parsed():
    s = pd.Series(["1,071", "952", "", "1,004"])
    out = data._num(s)
    assert out.iloc[0] == 1071 and out.iloc[1] == 952 and np.isnan(out.iloc[2]) and out.iloc[3] == 1004


def test_long_daytime_zero_run_is_treated_as_outage():
    raw = make_raw()
    raw.loc[300:340, ["Total", "East", "West"]] = 0  # 41 h of zeros incl. daytime
    h, q = data.build_hourly(raw)
    assert q["outage_zero_hours_set_missing"] == 41
    assert h.is_imputed.sum() == 41
    assert (h.Total.iloc[300:341] > 0).any(), "outage should be refilled with typical values, not zeros"


def test_short_night_zeros_are_kept():
    raw = make_raw()
    night = raw.index[(raw.Date.dt.hour.isin([1, 2, 3])) & (raw.Date.dt.day == 5)]
    raw.loc[night, ["Total", "East", "West"]] = 0  # 3 h at night: plausible real zeros
    h, q = data.build_hourly(raw)
    assert q["outage_zero_hours_set_missing"] == 0


def test_copied_day_is_detected_and_replaced():
    raw = make_raw()
    day_a = raw.Date.dt.normalize() == pd.Timestamp("2024-03-12")
    day_b = raw.Date.dt.normalize() == pd.Timestamp("2024-03-19")
    raw.loc[day_a, "Total"] = np.arange(24) * 7 + 3  # unique pattern
    raw.loc[day_b, "Total"] = raw.loc[day_a, "Total"].values  # exact copy a week later
    h, q = data.build_hourly(raw)
    assert q["duplicated_days"] == [("2024-03-12", "2024-03-19")]
    assert h.loc["2024-03-19", "is_imputed"].all()
    assert not h.loc["2024-03-12", "is_imputed"].any()


def test_short_gap_interpolated_long_gap_uses_weekly_profile():
    raw = make_raw()
    raw.loc[500:501, "Total"] = np.nan  # 2 h gap -> linear
    raw.loc[500:501, ["East", "West"]] = np.nan
    raw.loc[700:711, ["Total", "East", "West"]] = np.nan  # 12 h gap -> same weekday-hour median
    h, q = data.build_hourly(raw)
    assert q["gaps_le_3h"] == 1 and q["gaps_gt_3h"] == 1
    clean = make_raw().Total.values
    # the weekly-profile fill should be close to the true values (pattern repeats weekly + 3% noise)
    assert np.allclose(h.Total.values[700:712], clean[700:712], rtol=0.12, atol=3)
    assert h.Total.isna().sum() == 0


def test_total_repaired_from_sidewalks():
    raw = make_raw()
    raw.loc[123, "Total"] = np.nan
    h, q = data.build_hourly(raw)
    assert q["total_repaired_from_sidewalks"] == 1
    assert h.Total.iloc[123] == raw.East.iloc[123] + raw.West.iloc[123]


def test_daily_features_never_use_the_future():
    idx = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    y = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    target = pd.date_range("2024-05-01", periods=7)
    f1 = forecast.daily_features(y, target)
    y2 = y.copy()
    y2[y2.index >= "2024-04-25"] = 1e6  # change everything less than 7 days before target
    f2 = forecast.daily_features(y2, target[:1])
    assert np.allclose(f1.iloc[:1].values, f2.values, equal_nan=True)
