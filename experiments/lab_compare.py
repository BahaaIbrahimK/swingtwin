"""Compare the trips of a lab session: the twin's route against the baselines (GOALS.md).

For every route flight in a session folder (``route_*``), from the live twin's own record
(``live_twin.csv``: the swing the twin estimated during the flight from the drone's telemetry) and
the flight log:

* role: the twin's choice or a baseline (from the plan stored with the flight), route, trip time;
* peak swing during the trip (start to 2 s after it ends) and the twin's forecast of it;
* swing at B during the hold (max and RMS: what a release would see);
* the hover swing before the trip (RMS of the last 8 s: the ambient level that day);
* RMS swing during the trip minus the hover RMS: a rough "added swing" per flight;
* battery at the start, and whether the guard acted.

    .venv/Scripts/python experiments/lab_compare.py data/raw/session_2026-11-30
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(flight: Path) -> dict | None:
    meta = json.loads((flight / "meta.json").read_text())
    if meta.get("script_kind") != "route" or not (flight / "live_twin.csv").exists():
        return None
    if meta.get("refused") or meta.get("safety_stop") or meta.get("interrupted"):
        return None  # not flown, or not flown to the end: logged, not compared
    d = meta["flight_plan"]
    r = d["route"]
    w = meta["protocol"]["windows"]
    t0 = float(meta["protocol_t0_cf_s"])
    T = w["trip"][0][1]
    lv = pd.read_csv(flight / "live_twin.csv", index_col=0)
    s = lv["swing_deg"]
    t = lv.index.to_numpy() - t0
    trip = s[(t >= 0) & (t <= T + 2)]
    at_b = s[(t >= w["release"][0][0]) & (t <= w["release"][0][1])] if "release" in w else trip[:0]
    hover = s[(t >= -8) & (t < 0)]
    mot = pd.read_parquet(flight / "mot.parquet")
    rms = lambda x: float(np.sqrt(np.nanmean(np.square(x)))) if len(x) else float("nan")
    tw = json.loads((flight / "live_twin.json").read_text()) if (flight / "live_twin.json").exists() else {}
    band = (tw.get("band") or {})
    return {"flight": flight.name, "time": meta.get("host_takeoff_local"),
            "role": "baseline" if d.get("baseline") else "twin",
            "route": f"{r['shaper']} {r['duration_s']:g} s", "trip_s": round(T, 2),
            "peak_deg": round(float(trip.max()), 1),
            "forecast_peak_p50": round(band.get("peak_p50_deg", float("nan")), 1),
            "forecast_peak_p95": round(band.get("peak_p95_deg", float("nan")), 1),
            "at_B_max_deg": round(float(at_b.max()), 1) if len(at_b) else None,
            "at_B_rms_deg": round(rms(at_b), 1) if len(at_b) else None,
            "hover_rms_deg": round(rms(hover), 1), "trip_rms_deg": round(rms(trip), 1),
            "trip_minus_hover_rms": round(rms(trip) - rms(hover), 1),
            "battery_v": round(float(mot["pm.vbat"].iloc[:50].mean()), 2),
            "guard": "acted" if meta.get("guard_action") else "no action",
            "note": meta.get("note", "")}


def main(argv=None) -> pd.DataFrame:
    session = Path((argv or sys.argv[1:])[0])
    rows = [x for f in sorted(session.glob("route_*")) if (x := summarize(f))]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["note"]).to_string(index=False))
    if len(df):
        g = df.groupby("route")[["peak_deg", "at_B_max_deg", "at_B_rms_deg", "trip_rms_deg",
                                 "trip_minus_hover_rms", "trip_s"]].agg(["mean", "count"])
        print("\nby route:\n" + g.round(1).to_string())
        df.to_csv(session / "trip_comparison.csv", index=False)
    return df


if __name__ == "__main__":
    main()
