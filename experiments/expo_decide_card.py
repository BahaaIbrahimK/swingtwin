"""Numbers for the poster film's "Decide" card: the demo-1 plan's choice next to two plain routes.

The demo-1 plan (``plan_demo_4g_loiter.json``) screened its candidates and forecast only the one it
chose (ZVD, 1 s legs). For the poster, the same forecaster (C1 model with the plan's thrust scale,
noise-free added swing over the 4 g belief, 32 samples, seed 2026, the same round trip with a 5 s
hold) is run for the fastest plain route the acceleration limit allows (1.75 s legs) and a slow
plain route (4 s legs), so the card compares three routes on the same footing.

    .venv/Scripts/python experiments/expo_decide_card.py   ->  docs/lab_loop/expo_decide_card.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from twin_core import lab
from twin_core.decision.api import PayloadBelief
from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RoundTripSpec

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "data" / "raw" / "session_2026-11-30" / "plan_demo_4g_loiter.json"
OUT = REPO / "docs" / "lab_loop" / "expo_decide_card.json"
OPTIONS = (("Plain, fast", "none", 1.75), ("Plain, slow", "none", 4.0), ("Shaped (twin's choice)", "zvd", 1.0))


def main() -> dict:
    plan = json.loads(PLAN.read_text())
    dec, twin = plan["decision"], plan["twin"]
    b = dec["belief"]
    belief = PayloadBelief(b["mass"], b["mass_std"], b["length"], b["length_std"], b["damping"], b["damping_std"])
    model = lab.c1_config(twin["thrust_scale"]).with_vehicle(mass=twin["vehicle_kg"])
    r = dec["route"]
    design = dec["design"]
    limit = dec["settings"]["swing_limit_deg"]
    routes = [RoundTripSpec(tuple(r["start"]), tuple(r["via"]), d, s,
                            design["omega_n_rad_s"] if s != "none" else None,
                            design["zeta"] if s != "none" else 0.0, 0.0, r["hold_s"])
              for _, s, d in OPTIONS]
    with SimulationForecaster(model, None, workers=4) as fc:
        fcs = fc.forecast_many(routes, belief, dec["settings"]["n_samples"], dec["settings"]["seed"])
    rows = []
    for (label, s, d), route, f in zip(OPTIONS, routes, fcs):
        peaks = np.asarray(f.peak_swing_deg, float)
        rows.append({"label": label, "shaper": s, "leg_s": d, "trip_s": float(route.total_duration),
                     "peak_accel_mps2": float(peak_acceleration(route)),
                     "added_swing_p50_deg": float(np.median(peaks)),
                     "added_swing_p95_deg": float(np.percentile(peaks, 95)),
                     "p_exceed": float(np.mean(peaks > limit)),
                     "admissible": bool(np.mean(peaks > limit) <= 1 - dec["settings"]["confidence"]
                                        and peak_acceleration(route) <= dec["settings"]["a_max"])})
    out = {"source": str(PLAN.relative_to(REPO)), "swing_limit_deg": limit,
           "metric": "added swing (noise-free, over the belief), simulated", "options": rows}
    OUT.write_text(json.dumps(out, indent=1))
    for x in rows:
        print(f"{x['label']:24s} trip {x['trip_s']:5.2f} s  added p95 {x['added_swing_p95_deg']:5.1f} deg  "
              f"P(>{limit:g}) {x['p_exceed']:.2f}  ok {x['admissible']}")
    return out


if __name__ == "__main__":
    main()
