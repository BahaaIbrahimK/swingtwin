"""Train and validate the round-trip surrogate of the lab task (GOALS.md, step 4).

1. data: Latin-hypercube designs (plain, ZV, ZVD) simulated noise-free on the updated C1 model
   (``twin_core.surrogate.round_trip``), resumable;
2. split 80/20 at random (seed 2026), one GP per shaper and output fitted on the 80 %;
3. held-out accuracy per shaper: RMSE, MAE, R^2, max error, +-2 sigma coverage, for the added
   peak swing and the back-home time;
4. decision check: for the real beads (29 Nov identifications) and the rehearsal bead, the
   round-trip decision at the added-swing limit with the surrogate (and the exact simulator only
   to confirm the chosen trip) against the decision with the exact simulator alone; plus the time
   each takes;
5. the model is refitted on all rows and stored for ``lab_loop.py prepare --surrogate``.

    .venv/Scripts/python experiments/lab_surrogate.py            # data (~30 min) + fit + checks
    .venv/Scripts/python experiments/lab_surrogate.py --no-data  # reuse the stored data
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from twin_core import lab  # noqa: E402
from twin_core.decision.api import PayloadBelief  # noqa: E402
from twin_core.decision.decide import decide  # noqa: E402
from twin_core.decision.forecast import SimulationForecaster  # noqa: E402
from twin_core.decision.routes import SHAPERS  # noqa: E402
from twin_core.decision.shaping import closed_loop_design  # noqa: E402
from twin_core.surrogate import round_trip as rt  # noqa: E402

OUT = REPO / "docs" / "lab_loop"
DATA = OUT / "round_trip_data.parquet"
MODEL = OUT / "round_trip_surrogate.pkl"
REAL = REPO / "docs" / "real_flights" / "identification_real.csv"
LIMIT = 10.0


def metrics(y, m, sd) -> dict:
    e = m - y
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))), "max_abs": float(np.max(np.abs(e))),
            "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else math.nan,
            "coverage_2sd": float(np.mean(np.abs(e) <= 2 * sd))}


def beliefs() -> dict:
    out = {}
    df = pd.read_csv(REAL).set_index("flight")
    for name in ("identify_164616", "identify_170358"):
        r = df.loc[name]
        out[f"real {r.bead_g:g} g ({name})"] = PayloadBelief(
            r.mass_g / 1e3, r.mass_std_g / 1e3, r.length_eff_m, r.length_std_m, r.damping_per_s,
            r.damping_std_per_s)
    plan = REPO / "data/sim/rehearsal_2026-11-30/identify/flight_plan.json"
    if plan.exists():
        b = json.loads(plan.read_text())["decision"]["belief"]
        out["rehearsal 9 g (sim)"] = PayloadBelief(**b)
    return out


def decision_check(sur: rt.RoundTripSurrogate, workers: int) -> list[dict]:
    cfg = lab.c1_config()
    start, via = lab.trip_points()
    rows = []
    for name, belief in beliefs().items():
        design = closed_loop_design(cfg, belief)
        common = dict(vehicle_mass=lab.VEHICLE_KG, swing_limit_deg=LIMIT, design=design,
                      n_samples=32, seed=2026, hold_s=lab.TRIP_HOLD_S)
        t = time.time()
        with SimulationForecaster(cfg, None, workers=workers) as ex, \
                SimulationForecaster(cfg, None, workers=1) as screen:
            d_exact = decide(belief, start, via, ex, screen=screen, **common)
        t_exact = time.time() - t
        t = time.time()
        with SimulationForecaster(cfg, None, workers=workers) as ex:
            d_sur = decide(belief, start, via, rt.RoundTripSurrogateForecaster(sur),
                           confirm_samples=32, confirm_forecaster=ex, fallback=ex, **common)
        t_sur = time.time() - t

        def label(d):
            return (f"{d.route.shaper} {d.route.duration:g} s" if d.go else
                    "NO-GO: " + d.reasons[-1][:60])
        rows.append({"bead": name, "exact": label(d_exact), "surrogate": label(d_sur),
                     "agree": label(d_exact) == label(d_sur),
                     "exact_s": t_exact, "surrogate_s": t_sur,
                     "exact_trip_s": d_exact.expected_delivery_s if d_exact.go else None,
                     "surrogate_trip_s": d_sur.expected_delivery_s if d_sur.go else None,
                     "fallbacks": int(sum(c.used_fallback for c in d_sur.candidates))})
        print(rows[-1], flush=True)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--plain", type=int, default=300)
    ap.add_argument("--shaped", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-data", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    df = (pd.read_parquet(DATA) if args.no_data else
          rt.generate(rt.design(args.plain, args.shaped), DATA, args.workers))
    t_data = time.time() - t
    rng = np.random.default_rng(2026)
    test = rng.random(len(df)) < 0.2
    t = time.time()
    sur = rt.RoundTripSurrogate.fit(df[~test], lab.VEHICLE_KG)
    t_fit = time.time() - t
    acc = {}
    for shaper in SHAPERS:
        d = df[test & (df.shaper == shaper) & np.isfinite(df.back_home_s)]
        X = d[list(rt.input_names(shaper))].to_numpy()
        pk, pk_sd, bh, bh_sd = sur.predict(shaper, X)
        acc[shaper] = {"added_peak_deg": metrics(d.added_peak_deg.to_numpy(), pk, pk_sd),
                       "back_home_s": metrics(d.back_home_s.to_numpy(), bh, bh_sd)}
        a = acc[shaper]
        print(f"{shaper}: peak RMSE {a['added_peak_deg']['rmse']:.2f} deg (R2 "
              f"{a['added_peak_deg']['r2']:.3f}, 2sd {a['added_peak_deg']['coverage_2sd']:.0%}); "
              f"back home RMSE {a['back_home_s']['rmse']:.3f} s (R2 {a['back_home_s']['r2']:.3f})",
              flush=True)
    final = rt.RoundTripSurrogate.fit(df, lab.VEHICLE_KG)
    final.meta["trained_on"] = int(len(df))
    final.save(MODEL)
    checks = decision_check(final, args.workers)
    report = {"cases": int(len(df)), "test_rows": int(test.sum()),
              "censored": int((~np.isfinite(df.back_home_s)).sum()),
              "data_s": t_data, "fit_s": t_fit,
              "sim_s_per_case_core": float(df.wall_s.mean()), "accuracy": acc,
              "decision_check": checks, "limit_added_deg": LIMIT, "model": MODEL.relative_to(REPO).as_posix()}
    (OUT / "round_trip_surrogate.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"stored {MODEL.relative_to(REPO).as_posix()}")


if __name__ == "__main__":
    main()
