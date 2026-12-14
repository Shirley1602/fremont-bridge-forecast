"""Reproduce everything: python run_all.py --csv data/fremont_bridge.csv"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import data  # noqa: E402
import eda  # noqa: E402
import forecast  # noqa: E402
import dashboard  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/fremont_bridge.csv")
    ap.add_argument("--no-hourly", action="store_true", help="skip the hourly stretch task")
    a = ap.parse_args()
    os.makedirs("figures", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    t = time.time()
    raw = data.load_raw(a.csv)
    h, q = data.build_hourly(raw)
    d = data.to_daily(h)
    h.to_csv("outputs/hourly_clean.csv.gz")
    d.to_csv("outputs/daily_clean.csv")
    print("Data quality:", q)
    eda.run(h, d, q, "figures", "outputs")
    print(f"EDA done ({time.time()-t:.0f}s)")
    r = forecast.run(h, d, "figures", "outputs", do_hourly=not a.no_hourly)
    print(f"Forecast done ({time.time()-t:.0f}s). Best daily model: {r['best_model']}")
    if not a.no_hourly:
        dashboard.build()  # docs/index.html (needs the hourly outputs)
