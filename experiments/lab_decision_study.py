"""Which swing limit makes the laboratory round trip a real decision? (GOALS.md, step 3)

For the two real beads, as identified on 2026-11-29, the updated twin (C1 mass, thrust scale,
measured noise, rotor-wake forcing calibrated from the same flight) forecasts every candidate
round trip of the laboratory task: hover at 1.5 m, out 0.75 m to B, hold 2 s, back. Candidates:
plain / ZV / ZVD legs (closed-loop shaper design at the belief) x leg durations.

Every candidate is forecast once (exact simulator, common random numbers); the peak-swing samples
are stored, so the decision at any limit follows without new simulations:
admissible if P(peak > limit) <= 0.05 and |a| <= 2 m/s^2; the twin flies the admissible trip with
the smallest expected time back home. The study reports, per limit, the twin's choice, how many
candidates pass, and what the plain-fast and fixed-slow baselines would risk.

    .venv/Scripts/python experiments/lab_decision_study.py            # ~30 min on 4 cores
    .venv/Scripts/python experiments/lab_decision_study.py --report   # tables from the JSON
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core import lab
from twin_core.decision.api import PayloadBelief
from twin_core.decision.decide import A_MAX, CONFIDENCE, thrust_margin
from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RoundTripSpec
from twin_core.decision.shaping import closed_loop_design

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / "docs" / "real_flights"
OUT = REPO / "docs" / "lab_loop"
FLIGHTS = {"4 g": "identify_164616", "9 g": "identify_170358"}  # identification inside its 95 %
SHAPERS = ("none", "zv", "zvd")
DURATIONS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
LIMITS = (15.0, 20.0, 25.0, 30.0)
LEAD_S = 6.0  # the noise- and wake-driven swing is stationary when the trip starts
FAST, SLOW = ("none", 1.0), ("none", 4.0)  # baselines: plain fast trip, fixed slow trip


def belief_of(row: pd.Series) -> PayloadBelief:
    return PayloadBelief(row.mass_g / 1e3, row.mass_std_g / 1e3, row.length_eff_m,
                         row.length_std_m, row.damping_per_s, row.damping_std_per_s)


def run(n_samples: int, workers: int, seed: int = 2026) -> dict:
    ident = pd.read_csv(REAL / "identification_real.csv").set_index("flight")
    turb = json.loads((REAL / "results_real.json").read_text())["turbulence"]["flights"]
    cfg = lab.c1_config()
    start, via = lab.trip_points()
    out = {"settings": {"n_samples": n_samples, "seed": seed, "lead_s": LEAD_S,
                        "start": start, "via": via, "hold_s": lab.TRIP_HOLD_S,
                        "durations": DURATIONS, "shapers": SHAPERS, "limits": LIMITS,
                        "confidence": CONFIDENCE, "a_max": A_MAX,
                        "model": "C1 42 g, thrust x0.943, measured_c1 noise, wake q from the flight"},
           "beads": {}}
    for bead, flight in FLIGHTS.items():
        row = ident.loc[flight]
        belief = belief_of(row)
        q_in = turb[flight]["q_in"]
        design = closed_loop_design(cfg, belief)
        routes = [RoundTripSpec(start, via, d, s, design.omega_n if s != "none" else None,
                                design.zeta if s != "none" else 0.0, 0.0, lab.TRIP_HOLD_S)
                  for s in SHAPERS for d in DURATIONS]
        t = time.time()
        with SimulationForecaster(cfg, lab.c1_noise(), workers=workers, lead_s=LEAD_S,
                                  delivery_samples=4, payload_turbulence_q=q_in) as fc:
            fcs = fc.forecast_many(routes, belief, n_samples, seed)
        cands = []
        for r, f in zip(routes, fcs):
            d = np.asarray(f.delivery_time_s, float)
            cands.append({"shaper": r.shaper, "duration_s": r.duration,
                          "trip_s": r.total_duration, "peak_accel_mps2": peak_acceleration(r),
                          "peaks_deg": np.asarray(f.peak_swing_deg).tolist(),
                          "release_deg": np.asarray(f.release_swing_deg).tolist(),
                          "nominal_peak_deg": float(np.median(f.nominal_peak_swing_deg)),
                          "expected_back_home_s": float(d.mean()) if np.all(np.isfinite(d))
                          else math.inf})
        tm = thrust_margin(lab.VEHICLE_KG, belief)
        out["beads"][bead] = {"flight": flight, "belief": belief.__dict__, "wake_q_in": q_in,
                              "design": design.as_dict(), "thrust_ok": bool(tm.ok),
                              "thrust_to_weight": float(tm.thrust_to_weight),
                              "candidates": cands, "seconds": time.time() - t}
        print(f"{bead}: {len(routes)} trips x {n_samples} samples in {time.time() - t:.0f} s",
              flush=True)
    return out


def decisions(study: dict) -> pd.DataFrame:
    """Per bead and limit: the twin's choice, the number of admissible trips, baseline risks."""
    rows = []
    for bead, b in study["beads"].items():
        cands = b["candidates"]
        for limit in study["settings"]["limits"]:
            ok = []
            for c in cands:
                p = float(np.mean(np.asarray(c["peaks_deg"]) > limit))
                c_ok = (p <= 1 - CONFIDENCE + 1e-12 and c["peak_accel_mps2"] <= A_MAX + 1e-9
                        and math.isfinite(c["expected_back_home_s"]))
                if c_ok:
                    ok.append((c["expected_back_home_s"], p, c))
            best = min(ok, key=lambda x: (x[0], x[1])) if ok else None

            def risk(sh, d):
                c = next(c for c in cands if c["shaper"] == sh and c["duration_s"] == d)
                return float(np.mean(np.asarray(c["peaks_deg"]) > limit))

            rows.append({
                "bead": bead, "limit_deg": limit, "thrust_ok": b["thrust_ok"],
                "admissible": len(ok), "of": len(cands),
                "decision": ("NO-GO (thrust)" if not b["thrust_ok"] else
                             "NO-GO (no safe trip)" if best is None else
                             f"{best[2]['shaper']} {best[2]['duration_s']:g} s"),
                "twin_p_exceed": None if best is None else best[1],
                "twin_back_home_s": None if best is None else best[0],
                "twin_release_p50_deg": None if best is None else
                float(np.median(best[2]["release_deg"])),
                "fast_plain_p_exceed": risk(*FAST), "slow_plain_p_exceed": risk(*SLOW),
            })
    return pd.DataFrame(rows)


def candidate_table(study: dict) -> pd.DataFrame:
    rows = []
    for bead, b in study["beads"].items():
        for c in b["candidates"]:
            pk = np.asarray(c["peaks_deg"])
            rows.append({"bead": bead, "shaper": c["shaper"], "duration_s": c["duration_s"],
                         "trip_s": round(c["trip_s"], 2),
                         "peak_p50_deg": round(float(np.median(pk)), 1),
                         "peak_p95_deg": round(float(np.quantile(pk, 0.95)), 1),
                         "nominal_peak_deg": round(c["nominal_peak_deg"], 1),
                         "release_p50_deg": round(float(np.median(c["release_deg"])), 1),
                         "back_home_s": round(c["expected_back_home_s"], 2),
                         "accel_ok": c["peak_accel_mps2"] <= A_MAX + 1e-9})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    """A Markdown table without the optional ``tabulate`` dependency."""
    def cell(v):
        if isinstance(v, float):
            return "-" if not math.isfinite(v) else f"{v:.3g}"
        return "-" if v is None else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def report(study: dict) -> str:
    dec, cand = decisions(study), candidate_table(study)
    lines = ["# Laboratory round trip: decision vs swing limit (generated by "
             "experiments/lab_decision_study.py)", "",
             f"Model: {study['settings']['model']}. Trip: 1.5 m, out 0.75 m, hold 2 s, back. "
             f"{study['settings']['n_samples']} samples per trip; admissible if "
             f"P(peak > limit) <= 0.05 and |a| <= 2 m/s^2.", "",
             "## Decision per limit", "", md_table(dec), "",
             "## Every candidate trip", "", md_table(cand), ""]
    for bead, b in study["beads"].items():
        d = b["design"]
        lines.append(f"- {bead} ({b['flight']}): wake q = {b['wake_q_in']:.2f}, shaper design "
                     f"omega_n = {d['omega_n_rad_s']:.2f} rad/s, zeta = {d['zeta']:.3f}; "
                     f"thrust-to-weight {b['thrust_to_weight']:.2f}.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true", help="only rebuild the tables from the JSON")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "decision_study.json"
    if not args.report:
        path.write_text(json.dumps(run(args.samples, args.workers), indent=1))
    study = json.loads(path.read_text())
    (OUT / "decision_study.md").write_text(report(study), encoding="utf-8")
    print(decisions(study).to_string(index=False))


if __name__ == "__main__":
    main()
