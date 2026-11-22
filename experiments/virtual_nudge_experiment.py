"""Step 3: design and rehearse the identification flight in simulation.

1. Screen nudge distance x move time on the noise-free closed-loop model: keep candidates with
   |a_cmd| <= 2 m/s^2, swing <= 15 deg, taut cable, no motor cap.
2. Robust check: fly the full protocol for the best candidates under the assumed sensor noise
   (8 Monte Carlo seeds) and pick the largest nudge whose 95th-percentile peak swing <= 15 deg.
   (Step 3 found that Loco-like position noise alone keeps the payload swinging 3-5 deg in hover.)
3. Fly the chosen protocol once more with an independent seed (the "rehearsal flight"), save it
   in the real log format, and write the expected-lab-result figure and summary.

Run from the repository root:
    .venv/Scripts/python experiments/virtual_nudge_experiment.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from twin_core.io_flight import save_flight
from twin_core.models.params import load_config
from twin_core.protocol import nudge_protocol
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import (
    design_nudge,
    meta_for,
    plot_expected,
    robust_design,
    run_protocol,
    screen_designs,
    summarize,
)

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "cf21bl_swingtwin.yaml"))
    ap.add_argument("--noise", default="assumed_inflight", choices=sorted(NOISE_PRESETS))
    ap.add_argument("--mc-seeds", type=int, default=8, help="Monte Carlo seeds per candidate")
    ap.add_argument("--seed", type=int, default=100, help="seed of the rehearsal flight")
    ap.add_argument("--out", default=str(REPO / "data" / "sim" / "virtual_nudge_001"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    noise = NOISE_PRESETS[args.noise]

    print("1/3 noise-free screen of nudge distance x move time ...")
    table = design_nudge(args.config, distances=[0.15, 0.20, 0.25, 0.30, 0.35],
                         move_times=[0.8, 1.0, 1.2, 1.5])
    table.to_csv(out / "design_sweep.csv", index=False)
    screened = screen_designs(table)
    print(screened.round(3).to_string(index=False))

    print(f"2/3 robust check under noise '{args.noise}' ({args.mc_seeds} seeds per candidate) ...")
    best, runs, stats = robust_design(args.config, screened, noise, seeds=range(args.mc_seeds))
    runs.to_csv(out / "robust_runs.csv", index=False)
    stats.to_csv(out / "robust_stats.csv", index=False)
    print(stats.round(2).to_string(index=False))
    print(f"   chosen: {best.distance_m:.2f} m in {best.move_time_s:.2f} s "
          f"(95th-pct peak swing {best.p_swing:.1f} deg)")

    print(f"3/3 rehearsal flight (seed {args.seed}), saving flight, figure and summary ...")
    protocol = nudge_protocol(float(best.distance_m), float(best.move_time_s))
    protocol.validate()
    options = SimOptions(noise=noise, seed=args.seed)
    result = run_protocol(config, protocol, options)
    save_flight(out, result.logs, meta_for(config, protocol, options, args.config), result.truth)
    summary = summarize(result, protocol, config)
    summary["robust_p95_peak_swing_deg"] = float(best.p_swing)
    (out / "expected_summary.json").write_text(json.dumps(summary, indent=2))
    fig = plot_expected(result, protocol, out / "expected_lab_result.png")
    for k, v in summary.items():
        print(f"   {k}: {v:.4g}" if isinstance(v, float) else f"   {k}: {v}")
    print(f"   figure: {fig}")
    print("   flight script commands:")
    for c in protocol.cflib_commands():
        print("     ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()})


if __name__ == "__main__":
    main()
