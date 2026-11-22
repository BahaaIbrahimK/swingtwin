"""Step 4: identify payload mass, cable length and the hidden swing from a stored flight.

Works the same on simulated and real flights (both stored with twin_core.io_flight):
    1. thrust calibration from a no-payload hover flight of the same drone (+ its weighed mass),
    2. identification of the payload flight,
    3. identification.json + identification.png in the flight folder
       (the hidden truth is drawn only if the flight is a simulation).
With --monte-carlo N it also runs N independent simulated cases and reports accuracy and the
empirical coverage of the 95 % intervals (the uncertainty statement).

Examples (from the repository root):
    .venv/Scripts/python experiments/identify_flight.py --simulate-calibration
    .venv/Scripts/python experiments/identify_flight.py --monte-carlo 20
    .venv/Scripts/python experiments/identify_flight.py --flight data/raw/flight_007 \
        --calibration data/raw/cal_cf1 --vehicle-mass 0.0468
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from twin_core.identification.mass import calibrate_thrust
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.validation import SCALE_STD_KG, monte_carlo
from twin_core.io_flight import load_flight, save_flight
from twin_core.models.params import load_config
from twin_core.protocol import calibration_protocol
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import meta_for, run_protocol

from swingsim.twin import live_params_from

REPO = Path(__file__).resolve().parents[1]


def plot(result, truth, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = result.reconstruction
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for ax, axis in zip(axes, ("x", "y")):
        th, sd = np.degrees(rec[f"theta_{axis}"]), np.degrees(rec[f"theta_{axis}_std"])
        ax.fill_between(rec.index, th - 2 * sd, th + 2 * sd, color="C0", alpha=0.25,
                        label="twin estimate ±2σ")
        ax.plot(rec.index, th, color="C0", lw=1.2, label="twin estimate")
        if truth is not None:
            ax.plot(truth.index, np.degrees(truth[f"theta_{axis}"]), color="k", lw=0.9, ls="--",
                    label="hidden truth (simulation only)")
        ax.set_ylabel(f"swing toward +{axis} (deg)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    s = result.summary()
    lo, hi = s["length_95_m"]
    axes[0].set_title(f"{title}\nm_p = {s['payload_mass_g']:.2f} ± {s['payload_mass_std_g']:.2f} g,"
                      f"  L = {s['length_m']:.4f} m  (95 %: {lo:.4f}–{hi:.4f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "cf21bl_swingtwin.yaml"))
    ap.add_argument("--flight", default=str(REPO / "data" / "sim" / "virtual_nudge_001"))
    ap.add_argument("--calibration", default=str(REPO / "data" / "sim" / "calibration_001"))
    ap.add_argument("--vehicle-mass", type=float, default=None,
                    help="weighed vehicle mass in kg (default: config value)")
    ap.add_argument("--simulate-calibration", action="store_true",
                    help="(re)create the calibration flight in simulation first")
    ap.add_argument("--noise", default="assumed_inflight", choices=sorted(NOISE_PRESETS))
    ap.add_argument("--monte-carlo", type=int, default=0, metavar="N")
    args = ap.parse_args()

    config = load_config(args.config)
    m_q = args.vehicle_mass or config.vehicle.mass
    cal_dir = Path(args.calibration)
    cal_proto = calibration_protocol()
    if args.simulate_calibration or not (cal_dir / "meta.json").exists():
        print(f"simulating the calibration hover -> {cal_dir}")
        opts = SimOptions(noise=NOISE_PRESETS[args.noise], seed=777)
        cal_cfg = config.with_payload(None)
        res = run_protocol(cal_cfg, cal_proto, opts)
        save_flight(cal_dir, res.logs, meta_for(cal_cfg, cal_proto, opts, args.config), res.truth)

    cal_logs, cal_meta = load_flight(cal_dir)
    t0 = float(cal_meta.get("protocol_t0_cf_s", 0.0))
    (w0, w1), = cal_meta["protocol"]["windows"]["mass"]
    calibration = calibrate_thrust(cal_logs["mot"], (w0 + t0, w1 + t0), config.vehicle, m_q,
                                   SCALE_STD_KG)
    print(f"thrust calibration: kappa = {calibration.kappa:.4f}")

    logs, meta, truth = load_flight(args.flight, with_truth=True)
    result = identify_flight(logs, meta, config, calibration)
    summary = {**result.summary(), "calibration": calibration.to_dict(),
               "flight": str(args.flight),
               # full filter parameters (incl. biases and noise), so the live twin can load them
               "live_params": live_params_from(result, config, calibration, str(args.flight)).to_dict()}
    if truth is not None:
        rec = result.reconstruction
        err = rec.theta_x.to_numpy() - np.interp(rec.index, truth.index, truth.theta_x)
        summary["validation_against_hidden_truth"] = {
            "true_payload_mass_g": 1e3 * meta["payload"]["mass"],
            "true_cable_length_m": meta["payload"]["cable_length"],
            "theta_x_rms_error_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
        }
    out = Path(args.flight)
    (out / "identification.json").write_text(json.dumps(summary, indent=2))
    plot(result, truth, out / "identification.png", f"Identification of {out.name}")
    print(json.dumps(summary, indent=2))

    if args.monte_carlo:
        print(f"Monte Carlo: {args.monte_carlo} independent simulated cases ...")
        table = monte_carlo(args.config, range(1000, 1000 + args.monte_carlo),
                            NOISE_PRESETS[args.noise])
        mc_dir = REPO / "data" / "sim" / "identification_monte_carlo"
        mc_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(mc_dir / "cases.csv", index=False)
        stats = {
            "n_cases": len(table),
            "mass_error_g_mean": float(table.mass_error_g.mean()),
            "mass_error_g_rms": float(np.sqrt((table.mass_error_g**2).mean())),
            "mass_coverage_95": float(table.mass_covered_95.mean()),
            "length_error_pct_mean": float(table.length_error_pct.mean()),
            "length_error_pct_rms": float(np.sqrt((table.length_error_pct**2).mean())),
            "length_coverage_95": float(table.length_covered_95.mean()),
            "theta_rms_deg_mean": float(table.theta_rms_deg.mean()),
            "theta_within_2sigma_mean": float(table.theta_within_2sigma.mean()),
        }
        (mc_dir / "summary.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
