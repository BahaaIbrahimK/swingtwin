"""The live filter on real data: replay the 29 Nov flights row by row (GOALS.md, step 9).

During a flight the twin cannot use the smoother (it needs the future) nor the parameters of the
flight being flown (they are identified after it). So each real identification flight is fed,
packet by packet in radio arrival order, to ``LiveSwingEstimator`` with the parameters identified
on the OTHER flight with the same bead (held out), exactly what the live twin will do in the lab.
The causal estimate is compared with

* the offline smoother of the same flight (``docs/real_flights/reconstruction_<flight>.csv``), and
* the camera, for the filmed flight (identify_164616), with the camera mapping and clock offset
  found for the smoother (fixed) and re-fitted for the live estimate.

This is a replay of recorded data, not a live run: it shows that the filter tracks the real swing
causally with held-out parameters. Latency on the radio is measured in the lab.

    .venv/Scripts/python experiments/live_replay_real.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from twin_core.estimation import LiveSwingEstimator, estimates_frame  # noqa: E402
from twin_core.estimation.live_swing import rows_in_arrival_order  # noqa: E402
from twin_core.identification.pipeline import identify_flight  # noqa: E402
from twin_core.identification.validation import SCALE_STD_KG  # noqa: E402
from twin_core.io_flight import load_flight  # noqa: E402
from twin_core.lab import VEHICLE_KG, c1_config  # noqa: E402

SESSION = REPO / "data" / "raw" / "session_2026-11-29"
REAL = REPO / "docs" / "real_flights"
OUT = REPO / "docs" / "lab_loop"
PAIRS = {"identify_163742": "identify_164616", "identify_164616": "identify_163742",
         "identify_170358": "identify_172024", "identify_172024": "identify_170358"}
CAMERA_FLIGHT = "identify_164616"


def origin_z(meta: dict) -> float:
    return next((float(c["z"]) for c in meta.get("commands", []) if c.get("type") == "origin"), 0.0)


def calibration():
    from twin_core.identification.mass import calibrate_thrust
    from real_flights import CALIBRATION, mass_window_cf

    logs, meta = load_flight(SESSION / CALIBRATION)
    return calibrate_thrust(logs["mot"], mass_window_cf(meta), c1_config(None).vehicle, VEHICLE_KG,
                            SCALE_STD_KG)


def params_for(flight: str, cal):
    """Live parameters identified on ``flight`` (as the lab pipeline will build them)."""
    from swingsim.twin import live_params_from

    logs, meta = load_flight(SESSION / flight)
    res = identify_flight(logs, meta, c1_config(None), cal)
    return live_params_from(res, c1_config(None), cal, flight)


def replay_flight(flight: str, params) -> tuple[pd.DataFrame, dict]:
    logs, meta = load_flight(SESSION / flight)
    est = LiveSwingEstimator(params, floor_z=origin_z(meta))
    out = []
    t0 = time.perf_counter()
    rows = rows_in_arrival_order(logs)
    for b, r in rows:
        out += est.feed(b, r)
    cpu = time.perf_counter() - t0
    df = estimates_frame(out)
    return df, {"rows_fed": len(rows), "grid_rows": est.rows, "cpu_us_per_packet": 1e6 * cpu / len(rows),
                "nis": est.nis.state(), "summary": {k: v for k, v in est.summary().items()
                                                    if k not in ("latency",)},
                "floor_z": origin_z(meta), "protocol_t0_cf_s": float(meta["protocol_t0_cf_s"])}


def compare(live: pd.DataFrame, rec: pd.DataFrame, t0: float) -> dict:
    """Live (filtered, held-out parameters) vs the smoother, over the protocol (both active)."""
    lv = live[live.active & np.isfinite(live.theta_x)]
    common = lv.index.intersection(rec.index)
    common = common[(common >= t0)]
    a = np.degrees(np.column_stack([lv.loc[common, "theta_x"], lv.loc[common, "theta_y"]]))
    b = np.degrees(np.column_stack([rec.loc[common, "theta_x"], rec.loc[common, "theta_y"]]))
    d = a - b
    sx = np.degrees(lv.loc[common, ["sigma_x", "sigma_y"]].to_numpy())
    return {"n": int(len(common)),
            "rmse_deg": [float(np.sqrt(np.mean(d[:, i] ** 2))) for i in range(2)],
            "r": [float(np.corrcoef(a[:, i], b[:, i])[0, 1]) for i in range(2)],
            "within_2sigma_of_smoother": float(np.mean(np.abs(d) <= 2 * sx)),
            "live_sigma_median_deg": float(np.median(sx))}


def camera_check(live: pd.DataFrame, t0: float) -> dict:
    from video_swing import search_offset

    meta = json.loads((REAL / "video_track_bead_black.json").read_text())
    fit = next(c for c in meta["comparisons"] if c["flight"] == CAMERA_FLIGHT)
    video = pd.read_csv(REAL / "video_track_bead_black.csv")
    lv = live[live.active & np.isfinite(live.theta_x)]
    t = lv.index.to_numpy() - t0
    thx, thy = np.degrees(lv.theta_x.to_numpy()), np.degrees(lv.theta_y.to_numpy())
    sel = (t + fit["offset_s"] >= video.t_video_s.min()) & (t + fit["offset_s"] <= video.t_video_s.max())
    t, thx, thy = t[sel], thx[sel], thy[sel]
    cam = np.interp(t + fit["offset_s"], video.t_video_s, video.angle_deg.fillna(0.0))
    pred = fit["a"] * thx + fit["b"] * thy + fit["c_deg"]  # the smoother's mapping, unchanged
    refit = search_offset(video, t, thx, thy, np.arange(fit["offset_s"] - 0.3,
                                                        fit["offset_s"] + 0.3, 0.002))
    return {"flight": CAMERA_FLIGHT, "n": int(len(t)), "smoother_r": fit["r"],
            "smoother_rmse_deg": fit["rmse_deg"],
            "live_r_fixed_mapping": float(np.corrcoef(cam, pred)[0, 1]),
            "live_rmse_fixed_mapping_deg": float(np.sqrt(np.mean((cam - pred) ** 2))),
            "live_r_refit": refit["r"], "live_rmse_refit_deg": refit["rmse_deg"],
            "live_offset_refit_s": refit["offset_s"], "smoother_offset_s": fit["offset_s"]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cal = calibration()
    params = {f: params_for(f, cal) for f in PAIRS}
    result = {"note": "replay of recorded flights; parameters from the other flight with the same bead",
              "flights": {}}
    for flight, source in PAIRS.items():
        live, info = replay_flight(flight, params[source])
        rec = pd.read_csv(REAL / f"reconstruction_{flight}.csv", index_col=0)
        t0 = info["protocol_t0_cf_s"]
        live.to_csv(OUT / f"live_replay_{flight}.csv")
        entry = {"params_from": source, **info, "vs_smoother": compare(live, rec, t0)}
        if flight == CAMERA_FLIGHT:
            entry["vs_camera"] = camera_check(live, t0)
        result["flights"][flight] = entry
        v = entry["vs_smoother"]
        print(f"{flight} (params {source}): vs smoother r = {v['r'][0]:.3f}/{v['r'][1]:.3f}, "
              f"RMSE {v['rmse_deg'][0]:.2f}/{v['rmse_deg'][1]:.2f} deg, "
              f"{info['cpu_us_per_packet']:.0f} us per packet", flush=True)
        if "vs_camera" in entry:
            c = entry["vs_camera"]
            print(f"   camera: live r = {c['live_r_fixed_mapping']:.3f} (smoother's mapping), "
                  f"{c['live_r_refit']:.3f} refitted; smoother r = {c['smoother_r']:.3f}")
    (OUT / "live_replay.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
