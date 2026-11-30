"""The twin's loop in the laboratory, in one command (GOALS.md, step 7).

    prepare   identification flight (+ the calibration hover of the same battery)  ->
              1. thrust calibration (the drone's thrust scale today, from the hover)
              2. identification of the bead: mass, effective length, damping, with uncertainty
              3. the ambient swing the twin reconstructs from that flight, and the rotor-wake
                 forcing that reproduces it on the model (``lab.calibrate_wake``)
              4. the decision for the round trip: thrust GO/NO-GO, then the fastest plain / ZV /
                 ZVD trip with P(peak swing <= limit) >= 0.95 (exact simulator of the updated
                 model; candidates screened at the belief mean, forecast fastest-first, rejected
                 early once the limit is certainly broken)
              5. the forecast band of the chosen trip (what the dashboard shows as "predicted")
              6. the flight plan for ``fly_route.py``: Poly4D pieces + decision + live-twin
                 parameters + band; a NO-GO is written too (fly_route refuses it)

    .venv/Scripts/python experiments/lab_loop.py prepare \\
        --flight data/raw/session_2026-12-xx/identify_HHMMSS \\
        --calibration data/raw/session_2026-12-xx/calibration_HHMMSS --limit 25
    .venv/Scripts/python experiments/flight_scripts/fly_route.py --uri radio://0/80/2M/E7E7E7E703 \\
        --plan data/raw/session_2026-12-xx/identify_HHMMSS/flight_plan.json --dashboard
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from twin_core import lab  # noqa: E402
from twin_core.decision.api import PayloadBelief  # noqa: E402
from twin_core.decision.decide import CONFIDENCE, DEFAULT_DURATIONS, decide  # noqa: E402
from twin_core.decision.forecast import SimulationForecaster  # noqa: E402
from twin_core.decision.shaping import closed_loop_design  # noqa: E402
from twin_core.identification.mass import calibrate_thrust  # noqa: E402
from twin_core.identification.pipeline import identify_flight  # noqa: E402
from twin_core.identification.validation import SCALE_STD_KG  # noqa: E402
from twin_core.io_flight import load_flight  # noqa: E402
from twin_core.live_trip import forecast_band  # noqa: E402

DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
LEAD_S = 6.0


def mass_window(meta) -> tuple[float, float]:
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    (w0, w1), = meta["protocol"]["windows"]["mass"]
    return w0 + t0, w1 + t0


def identify(flight: Path, calibration: Path, vehicle_kg: float, log=print) -> dict:
    """Steps 1-3: thrust calibration, identification, ambient swing."""
    from swingsim.twin import live_params_from

    cfg_id = lab.c1_config(None).with_vehicle(mass=vehicle_kg)  # identification: nominal curve
    cal_logs, cal_meta = load_flight(calibration)
    cal = calibrate_thrust(cal_logs["mot"], mass_window(cal_meta), cfg_id.vehicle, vehicle_kg,
                           SCALE_STD_KG)
    log(f"  thrust scale today: {cal.kappa:.4f} (29 Nov: {lab.THRUST_SCALE:.4f})")
    logs, meta = load_flight(flight)
    res = identify_flight(logs, meta, cfg_id, cal)
    s = res.summary()
    belief = PayloadBelief.from_identification(s)
    ambient = lab.ambient_swing_rms(res.reconstruction, meta)
    log(f"  bead: {s['payload_mass_g']:.2f} +- {s['payload_mass_std_g']:.2f} g, "
        f"L_eff {s['length_m']:.3f} +- {s['length_std_m']:.3f} m, "
        f"damping {s['swing_damping_per_s']:.2f} 1/s; ambient swing {ambient:.1f} deg RMS")
    return {"calibration": cal, "result": res, "summary": s, "belief": belief,
            "ambient_rms_deg": ambient, "live_params": live_params_from(res, cfg_id, cal,
                                                                        str(flight))}


def prepare(flight: Path, calibration: Path, limit: float, distance: float = lab.TRIP_DISTANCE_M,
            direction: str = "+x", hold_s: float = lab.TRIP_HOLD_S,
            height: float = lab.HOVER_HEIGHT_M, n_samples: int = 32, workers: int = 4,
            vehicle_kg: float = lab.VEHICLE_KG, durations=DEFAULT_DURATIONS,
            band_runs: int = 32, out: Path | None = None, metric: str = "added",
            guard_limit: float = 35.0, surrogate: Path | None = None, log=print) -> dict:
    """``metric``: ``added`` limits the swing the trip itself adds (noise-free closed-loop
    forecast over the belief: the part the route controls; the rotor-wake buffeting is there
    whatever the route) and the guard watches the total swing against ``guard_limit``;
    ``total`` limits the total peak swing (noise and wake included), as the proposal did."""
    if metric not in ("added", "total"):
        raise ValueError("metric must be 'added' or 'total'")
    times = {}
    t = time.time()
    log("1-3 identification")
    ident = identify(flight, calibration, vehicle_kg, log)
    times["identify_s"] = time.time() - t
    belief, s = ident["belief"], ident["summary"]

    t = time.time()
    model = lab.c1_config(ident["calibration"].kappa).with_vehicle(mass=vehicle_kg)
    wake = lab.calibrate_wake(belief.mass, belief.length, belief.damping,
                              ident["ambient_rms_deg"], workers=workers, height=height,
                              thrust_scale=ident["calibration"].kappa)
    times["wake_s"] = time.time() - t
    log(f"  rotor-wake forcing q = {wake.q_in:.2f}"
        + (" (ambient below the no-wake level: q = 0)" if wake.saturated else ""))

    t = time.time()
    log("4 decision")
    start, via = lab.trip_points((0.0, 0.0), distance, DIRECTIONS[direction], height)
    design = closed_loop_design(model, belief)
    noise = lab.c1_noise()
    fc_args = (dict(noise=None) if metric == "added" else
               dict(noise=noise, lead_s=LEAD_S, delivery_samples=4,
                    payload_turbulence_q=wake.q_in, early_stop=(limit, 1.0 - CONFIDENCE)))
    common = dict(vehicle_mass=vehicle_kg, swing_limit_deg=limit, durations=durations,
                  design=design, n_samples=n_samples, seed=2026, hold_s=hold_s)
    if surrogate is not None:
        # the surrogate screens every candidate in seconds; the exact model confirms the chosen
        # trip with independent samples and answers candidates outside the surrogate's box
        if metric != "added":
            raise ValueError("the round-trip surrogate predicts the added (noise-free) swing: "
                             "use it with --metric added")
        from twin_core.surrogate.round_trip import (RoundTripSurrogate,
                                                    RoundTripSurrogateForecaster)
        fast = RoundTripSurrogateForecaster(RoundTripSurrogate.load(surrogate))
        with SimulationForecaster(model, None, workers=workers) as exact:
            dec = decide(belief, start, via, fast, confirm_samples=n_samples,
                         confirm_forecaster=exact, fallback=exact, **common)
        log(f"  surrogate: {fast.calls} forecasts, "
            f"{sum(c.used_fallback for c in dec.candidates)} by the exact fallback")
    else:
        with SimulationForecaster(model, workers=workers, **fc_args) as fc, \
                SimulationForecaster(model, None, workers=1) as screen:
            dec = decide(belief, start, via, fc, screen=screen, **common)
    times["decide_s"] = time.time() - t
    log("  " + "; ".join(dec.reasons))

    band = None
    if dec.go:
        t = time.time()
        log("5 forecast band of the chosen trip")
        band = forecast_band(model, dec.route, belief, limit, n_runs=band_runs, noise=noise,
                             wake_q=wake.q_in, lead_s=LEAD_S, workers=workers)
        times["band_s"] = time.time() - t
        log(f"  forecast peak: median {band.peak_p50_deg:.1f} deg, p95 {band.peak_p95_deg:.1f} deg")

    plan = dec.flight_plan() or {"format": "swingtwin.flight_plan/1", "decision": dec.summary(),
                                 "pieces": []}
    plan["live"] = {"params": ident["live_params"].to_dict(),
                    "band": None if band is None else band.to_dict(),
                    "wake_q": wake.q_in, "wake": wake.to_dict(),
                    "ambient_rms_deg": ident["ambient_rms_deg"],
                    "guard_limit_deg": guard_limit if metric == "added" else limit}
    plan["twin"] = {"identification_flight": str(flight), "calibration_flight": str(calibration),
                    "thrust_scale": ident["calibration"].kappa, "vehicle_kg": vehicle_kg,
                    "identification": {k: v for k, v in s.items() if _jsonable(v)},
                    "design": design.as_dict(), "direction": direction, "times_s": times,
                    "swing_metric": metric, "surrogate": None if surrogate is None else str(surrogate),
                    "candidates": dec.table().replace({np.nan: None}).to_dict("records")}
    out = Path(out) if out else Path(flight) / "flight_plan.json"
    out.write_text(json.dumps(plan, indent=1, default=_default))
    log(f"6 flight plan: {out}  ({'GO' if dec.go else 'NO-GO'}; "
        f"{sum(times.values()):.0f} s in total: "
        + ", ".join(f"{k[:-2]} {v:.0f} s" for k, v in times.items()) + ")")
    return {"plan": plan, "path": out, "decision": dec, "band": band, "wake": wake,
            "ident": ident, "times": times}


def baseline(plan_path: Path, shaper: str, leg_s: float, out: Path | None = None,
             n_samples: int = 32, workers: int = 4, band_runs: int = 32, log=print) -> dict:
    """A plan for ONE named trip (a baseline the twin did not choose: plain and fast, or a fixed
    slow speed), for the same bead and trip as the twin's plan ``plan_path``. The twin still
    forecasts it (added swing, band), so its prediction for the baseline is on record too. Only
    the drone's own limits refuse it (acceleration above a_max, thrust margin)."""
    from twin_core.decision.decide import A_MAX
    from twin_core.decision.kinematics import peak_acceleration
    from twin_core.decision.routes import RoundTripSpec
    from twin_core.estimation import LiveParams  # noqa: F401  (plan carries the dict)

    src = json.loads(Path(plan_path).read_text())
    d, tw, live = src["decision"], src["twin"], src["live"]
    if not d.get("thrust_ok"):
        raise SystemExit("refused: the payload fails the thrust margin (NO-GO on thrust)")
    r0 = d["route"] if d.get("route") else None
    start = tuple(r0["start"]) if r0 else tuple(lab.trip_points()[0])
    via = tuple(r0["via"]) if r0 else tuple(lab.trip_points()[1])
    hold = float(r0["hold_s"]) if r0 else lab.TRIP_HOLD_S
    design = tw["design"]
    route = (RoundTripSpec(start, via, leg_s, hold_s=hold) if shaper == "none" else
             RoundTripSpec(start, via, leg_s, shaper, design["omega_n_rad_s"], design["zeta"],
                           hold_s=hold))
    acc = peak_acceleration(route)
    if acc > A_MAX + 1e-9:
        raise SystemExit(f"refused: peak commanded acceleration {acc:.2f} > {A_MAX:g} m/s^2")
    belief = PayloadBelief(**d["belief"])
    model = lab.c1_config(tw["thrust_scale"]).with_vehicle(mass=tw["vehicle_kg"])
    limit = float(d["settings"]["swing_limit_deg"])
    with SimulationForecaster(model, None, workers=workers) as ex:
        f = ex.forecast(route, belief, n_samples, np.random.default_rng(2026))
    p_exceed = float(np.mean(np.asarray(f.peak_swing_deg) > limit))
    band = forecast_band(model, route, belief, limit, n_runs=band_runs, noise=lab.c1_noise(),
                         wake_q=float(live["wake_q"]), lead_s=LEAD_S, workers=workers)
    home = np.asarray(f.delivery_time_s, float)
    summary = {**d, "go": True, "baseline": True,
               "reasons": [f"BASELINE (not the twin's choice): {shaper} legs of {leg_s:g} s; "
                           f"the twin forecasts P(added swing > {limit:g} deg) = {p_exceed:.3f}"],
               "route": {"start": list(start), "via": list(via), "goal": list(start),
                         "duration_s": leg_s, "shaper": shaper,
                         "omega_n_rad_s": route.omega_n, "zeta": route.zeta, "yaw_rad": 0.0,
                         "total_duration_s": route.total_duration, "peak_accel_mps2": acc,
                         "kind": "round_trip", "hold_s": hold,
                         "release_window_s": list(route.release_window)},
               "p_exceed": p_exceed,
               "expected_delivery_s": float(home.mean()) if np.all(np.isfinite(home)) else None,
               "best_admissible": None}
    plan = {"format": "swingtwin.flight_plan/1", "decision": summary,
            "pieces": [{"duration": p.duration, "x": list(p.x), "y": list(p.y), "z": list(p.z),
                        "yaw": list(p.yaw)} for p in route.poly4d_pieces()],
            "live": {**live, "band": band.to_dict()},
            "twin": {**tw, "baseline_of": str(plan_path),
                     "baseline_forecast": {"added_peak_p50_deg": float(np.median(f.peak_swing_deg)),
                                           "added_peak_p95_deg": float(np.quantile(f.peak_swing_deg, 0.95)),
                                           "p_exceed": p_exceed}}}
    out = Path(out) if out else Path(plan_path).with_name(f"baseline_{shaper}_{leg_s:g}s.json")
    out.write_text(json.dumps(plan, indent=1, default=_default))
    log(f"baseline plan {out}: {shaper} {leg_s:g} s legs, twin forecast added swing "
        f"median {np.median(f.peak_swing_deg):.1f} deg, P(> {limit:g} deg) = {p_exceed:.3f}")
    return plan


def _jsonable(v) -> bool:
    try:
        json.dumps(v, default=_default)
        return True
    except TypeError:
        return False


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(type(o))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="identification flight -> decision -> flight plan")
    p.add_argument("--flight", type=Path, required=True, help="identification flight folder")
    p.add_argument("--calibration", type=Path, required=True, help="calibration hover folder")
    p.add_argument("--limit", type=float, default=10.0,
                   help="swing limit (deg; with --metric added: the added swing, default 10)")
    p.add_argument("--distance", type=float, default=lab.TRIP_DISTANCE_M)
    p.add_argument("--direction", choices=sorted(DIRECTIONS), default="+x")
    p.add_argument("--hold", type=float, default=lab.TRIP_HOLD_S)
    p.add_argument("--height", type=float, default=lab.HOVER_HEIGHT_M)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--vehicle-g", type=float, default=1e3 * lab.VEHICLE_KG,
                   help="drone with battery and deck, weighed today (g)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--metric", choices=("added", "total"), default="added",
                   help="added: limit the swing the trip adds (default); total: the total peak")
    p.add_argument("--guard-limit", type=float, default=35.0,
                   help="with --metric added: total-swing ceiling for the in-flight guard (deg)")
    p.add_argument("--surrogate", type=Path, default=None,
                   help="round-trip surrogate (docs/lab_loop/round_trip_surrogate.pkl): screen in "
                        "seconds, confirm the chosen trip by exact simulation")
    b = sub.add_parser("baseline", help="a plan for one named trip (plain fast / fixed slow)")
    b.add_argument("--plan", type=Path, required=True, help="the twin's flight_plan.json")
    b.add_argument("--shaper", choices=("none", "zv", "zvd"), default="none")
    b.add_argument("--leg", type=float, required=True, help="leg duration (s)")
    b.add_argument("--out", type=Path, default=None)
    b.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == "baseline":
        baseline(args.plan, args.shaper, args.leg, args.out, workers=args.workers)
    elif args.cmd == "prepare":
        prepare(args.flight, args.calibration, args.limit, args.distance, args.direction,
                args.hold, args.height, args.samples, args.workers, args.vehicle_g / 1e3,
                out=args.out, metric=args.metric, guard_limit=args.guard_limit,
                surrogate=args.surrogate)


if __name__ == "__main__":
    main()
