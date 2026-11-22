"""Closed-loop validation of the decision layer: identify -> decide -> upload -> fly.

The operational sequence the decision layer assumes, run end to end on the virtual drone:

  0. per-drone thrust calibration hover without payload (once per drone/battery);
  1. pick up the payload; identification hover + nudge (Step 3/4 protocol);
  2. identify the payload from the drone's own logs (mass, length, damping, with uncertainty);
  3. decide: thrust margin, shaper design from the twin's closed-loop mode, forecast of every
     candidate route with the sensor noise, GO/NO-GO and the fastest admissible route;
  4. the return arrow: the route's Poly4D pieces are written to the trajectory memory, defined
     and started through the firmware HL-commander replica (``decision.execute``);
  5. compare the realised outcome with the forecast.

Step 4 is flown ``--runs`` times on ``CrazyflieSim`` (hybrid cable model, supervisor, uploaded
trajectory) with the *true* payload and independent noise seeds; the forecast used the twin's
*identified* belief on the other simulator (``FlightSimulator``), so model, belief and noise
realisation all differ between forecast and realisation. The realised delivery time is measured
noise-free (coordination rule in ``decision/metrics.py``).

A second payload, the nominal 12 g bead (identified in Step 4), checks the refusal: NO-GO on the
thrust margin, no flight plan.

    .venv/Scripts/python experiments/decision_closed_loop.py [--runs 40] [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from twin_core.decision.api import PayloadBelief
from twin_core.decision.decide import decide
from twin_core.decision.execute import fly_route_in_crazyflie
from twin_core.decision.forecast import NOISY_LEAD_S, SWING_WINDOW_S, SimulationForecaster
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RouteSpec
from twin_core.decision.shaping import design_shaper
from twin_core.identification.mass import calibrate_thrust
from twin_core.identification.pipeline import identify_flight
from twin_core.io_flight import save_flight
from twin_core.models.params import load_config
from twin_core.protocol import calibration_protocol, nudge_protocol
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import meta_for, run_protocol

from decision_trade_study import ScreenCache  # same folder: batched noise-free screen

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "cf21bl_swingtwin.yaml"
OUT = ROOT / "data" / "sim" / "decision_closed_loop"
DOCS = ROOT / "docs" / "decision"
TRUE_MASS, TRUE_LENGTH = 0.0065, 0.30
START, GOAL = (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)
DURATIONS = tuple(np.round(np.arange(0.75, 4.01, 0.25), 2))


def _fly(args):
    config, route, m, L, b, noise, seed, lead, settle = args
    ex = fly_route_in_crazyflie(config, route, m, L, b, noise=noise, seed=seed, lead_s=lead,
                                settle_s=settle)
    return {"seed": seed, "peak_swing_deg": ex.outcome.peak_swing_deg,
            "delivery_time_s": ex.outcome.delivery_time_s,
            "min_tension_n": ex.outcome.min_tension_n, "capped_ticks": ex.outcome.capped_ticks,
            "upload_ok": ex.upload_ok, "start_result": ex.start_result,
            "mem_writes": sum(c["type"] == "mem_write" for c in ex.commands)}


def identify(config, noise, seed: int, out: Path) -> dict:
    """Steps 0-2: calibration hover, identification flight (true payload), identification."""
    cal_proto = calibration_protocol()
    cal = run_protocol(config.with_payload(None), cal_proto,
                       SimOptions(noise=noise, seed=10_000 + seed))
    calibration = calibrate_thrust(cal.logs["mot"], cal_proto.windows("mass")[0], config.vehicle,
                                   config.vehicle.mass, 1e-5)
    true_cfg = config.with_payload(replace(config.payload, mass=TRUE_MASS,
                                           cable_length=TRUE_LENGTH))
    proto = nudge_protocol(0.25, 1.2)
    options = SimOptions(noise=noise, seed=seed)
    flight = run_protocol(true_cfg, proto, options)
    meta = meta_for(true_cfg, proto, options, CONFIG_PATH)
    save_flight(out / "identification_flight", flight.logs, meta, truth=flight.truth)
    result = identify_flight(flight.logs, meta, config, calibration)
    return result.summary()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=int, default=120)
    ap.add_argument("--confirm-samples", type=int, default=100,
                    help="independent confirmation samples for a candidate that passes "
                         "(0 = none: the selection estimate is then biased low)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reuse", action="store_true",
                    help="skip identification and decision: re-fly the saved decision "
                         "(more --runs for a tighter estimate of the realised exceedance)")
    args = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    noise = NOISE_PRESETS["assumed_inflight"]
    b_true = config.payload.pivot_damping / (TRUE_MASS * TRUE_LENGTH**2)
    saved = OUT / "closed_loop_validation.json"
    if args.reuse and saved.exists():
        prev = json.loads(saved.read_text())
        summary, design_d, decision_d = prev["identification"], prev["design"], prev["decision"]
        forecast_d = prev["forecast"]
        r = decision_d["route"]
        route = RouteSpec(tuple(r["start"]), tuple(r["goal"]), r["duration_s"], r["shaper"],
                          r["omega_n_rad_s"], r["zeta"], r["yaw_rad"])
        print(f"reusing the saved decision: {r['shaper']} in {r['duration_s']} s", flush=True)
    else:
        summary, design_d, decision_d, forecast_d, route = decide_route(config, noise, args, t0,
                                                                         b_true)

    # 4: fly the decided route through the trajectory memory, true payload, independent seeds
    jobs = [(config, route, TRUE_MASS, TRUE_LENGTH, b_true, noise, 900_000 + i, NOISY_LEAD_S,
             SWING_WINDOW_S) for i in range(args.runs)]
    jobs.append((config, route, TRUE_MASS, TRUE_LENGTH, b_true, None, 0, 0.5, 6.0))  # delivery
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        flown = list(pool.map(_fly, jobs))
    noisy, clean = flown[:-1], flown[-1]
    peaks = np.array([r["peak_swing_deg"] for r in noisy])
    k = int(np.sum(peaks > 15.0))
    n = len(peaks)
    from scipy.stats import beta

    ci = (float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
          float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)
    result = {
        "truth": {"mass_g": 1e3 * TRUE_MASS, "length_m": TRUE_LENGTH, "damping_per_s": b_true},
        "identification": summary,
        "design": design_d,
        "decision": decision_d,
        "forecast": forecast_d,
        "realised": {"runs": n, "exceed_count": k, "exceed_fraction": k / n,
                     "exceed_fraction_95ci": ci, "within_limit_fraction": 1 - k / n,
                     "swing_p50_deg": float(np.quantile(peaks, 0.5)),
                     "swing_p95_deg": float(np.quantile(peaks, 0.95)),
                     "peak_samples_deg": [float(x) for x in peaks],
                     "delivery_time_noise_free_s": clean["delivery_time_s"],
                     "all_uploads_ok": all(r["upload_ok"] and r["start_result"] == 0
                                           for r in flown),
                     "mem_writes_per_upload": noisy[0]["mem_writes"],
                     "min_tension_n": float(min(r["min_tension_n"] for r in flown)),
                     "capped_runs": int(sum(r["capped_ticks"] > 0 for r in flown))},
    }

    # the nominal 12 g bead (Step 4 identification): refused on the thrust margin
    ident12 = json.loads((ROOT / "data" / "sim" / "virtual_nudge_001" /
                          "identification.json").read_text())
    belief12 = PayloadBelief.from_identification(ident12)
    dec12 = decide(belief12, START, GOAL, None, vehicle_mass=config.vehicle.mass,
                   durations=DURATIONS, design=design_shaper("free_support", belief12,
                                                             vehicle_mass=config.vehicle.mass),
                   evaluate_when_no_go=False)
    result["bead_12g"] = {"go": dec12.go, "reasons": dec12.reasons,
                          "flight_plan": dec12.flight_plan(),
                          "thrust_to_weight": dec12.thrust.thrust_to_weight}
    result["wall_s"] = time.perf_counter() - t0
    (OUT / "closed_loop_validation.json").write_text(json.dumps(result, indent=2, default=float))
    (DOCS / "closed_loop_validation.json").write_text(json.dumps(result, indent=2, default=float))
    figure(result, DOCS / "fig_closed_loop.png")
    print(json.dumps({k: v for k, v in result.items() if k in ("forecast", "realised", "bead_12g")},
                     indent=2, default=float)[:3000])


def decide_route(config, noise, args, t0, b_true):
    """Steps 0-3: identify the payload while hovering, then decide."""
    summary = identify(config, noise, args.seed, OUT)
    belief = PayloadBelief.from_identification(summary)
    print(f"[{time.perf_counter() - t0:5.0f} s] identified: {summary['payload_mass_g']:.2f} +- "
          f"{summary['payload_mass_std_g']:.2f} g, L = {summary['length_m']:.4f} +- "
          f"{summary['length_std_m']:.4f} m, b = {summary['swing_damping_per_s']:.3f} +- "
          f"{summary['swing_damping_std_per_s']:.3f} /s (truth {1e3 * TRUE_MASS:g} g, "
          f"{TRUE_LENGTH} m, {b_true:.3f} /s)", flush=True)
    design = design_shaper("closed_loop", belief, config=config)
    with SimulationForecaster(config, noise, workers=args.workers, delivery_samples=8,
                              early_stop=(15.0, 0.05)) as full,             SimulationForecaster(config, None, workers=args.workers) as clean:
        screen = ScreenCache(clean)  # noise-free nominal outcomes, primed in one batch
        candidates = [RouteSpec(START, GOAL, float(T), k, design.omega_n if k != "none" else None,
                                design.zeta if k != "none" else 0.0)
                      for k in ("none", "zv", "zvd") for T in DURATIONS]
        screen.prime([r for r in candidates if peak_acceleration(r) <= 2.0 + 1e-9], belief)
        dec = decide(belief, START, GOAL, full, vehicle_mass=config.vehicle.mass,
                     durations=DURATIONS, design=design, n_samples=args.n_samples, seed=2026,
                     screen=screen, confirm_samples=args.confirm_samples or None)
        runs_forecast = full.runs + clean.runs
    print(f"[{time.perf_counter() - t0:5.0f} s] decision: {'GO' if dec.go else 'NO-GO'}; "
          + " | ".join(dec.reasons), flush=True)
    if not dec.go:
        raise SystemExit("the validation payload should be a GO")
    (DOCS / "flight_plan_example.json").write_text(json.dumps(dec.flight_plan(), indent=2))
    dec.table().to_csv(OUT / "decision_candidates.csv", index=False)
    chosen = dec.chosen
    fc = chosen.forecast
    forecast_d = {"p_exceed": dec.p_exceed, "p_exceed_selection": chosen.p_exceed,
                  "confirm_samples": args.confirm_samples,
                  "confirm_swing_p95_deg": chosen.confirm_swing_p95_deg,
                  "swing_p50_deg": chosen.swing_p50_deg,
                  "swing_p95_deg": chosen.swing_p95_deg,
                  "expected_delivery_s": chosen.expected_delivery_s,
                  "delivery_range_s": [float(np.min(fc.delivery_time_s)),
                                       float(np.max(fc.delivery_time_s))],
                  "peak_samples_deg": [float(x) for x in fc.peak_swing_deg],
                  "closed_loop_runs": runs_forecast}
    return summary, design.as_dict(), dec.summary(), forecast_d, dec.route


def figure(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.array(result["forecast"]["peak_samples_deg"])
    r = np.array(result["realised"]["peak_samples_deg"])
    bins = np.arange(np.floor(min(f.min(), r.min())), np.ceil(max(f.max(), r.max(), 15.5)) + 0.5,
                     0.5)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.hist(f, bins, weights=np.full(len(f), 1 / len(f)), color="#2a78d6", alpha=0.55,
            label=f"forecast: twin belief on FlightSimulator ({len(f)} samples)",
            edgecolor="#fcfcfb")
    ax.hist(r, bins, weights=np.full(len(r), 1 / len(r)), histtype="step", color="#eb6834", lw=2,
            label=f"realised: true payload, CrazyflieSim + uploaded trajectory ({len(r)} runs)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.axvline(15.0, color="#52514e", ls="--", lw=1)
    ax.text(15.0, ax.get_ylim()[1] * 0.62, " 15° limit", fontsize=8, color="#52514e", va="top")
    d = result["decision"]["route"]
    kind = "unshaped" if d["shaper"] == "none" else d["shaper"].upper()
    ax.set_title(f"Peak swing of the decided route ({kind}, "
                 f"{d['duration_s']:g} s for 1 m), with sensor noise", loc="left", fontsize=10)
    ax.set_xlabel("Peak swing, route start to 2 s after the command ends (°)")
    ax.set_ylabel("Fraction of runs")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
