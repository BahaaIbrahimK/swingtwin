"""Which in-flight action should the swing guard take: none, hold, or slow down?

The same flight is flown in SwingSim's stepped session (the virtual Crazyflie with the firmware
replica, the live twin and its guard; no wall-clock pacing) for many sensor-noise seeds and each
guard policy:
  * ``none``  the guard switched off;
  * ``hold``  the guard stops the drone at its current position estimate (the first design);
  * ``slow``  the guard re-plans the move in progress to the same target with a longer duration.

Flight: a 6.5 g bead on 0.30 m (identified by the twin from the stored identification flight of
the closed-loop validation), assumed in-flight sensor noise, take-off to 1 m, 15 s of hover, then
an aggressive 1 m move whose own swing exceeds the guard's 15 deg limit.

Scores (true swing from the simulator's hidden truth, from the move command on):
  peak swing, time above the limit, time to arrive (stays within 10 cm of the target from then on),
  final position error, number of guard actions and the time of the first one.

Every seed is flown with every policy, and a seed gives the same flight up to the guard's first
action, so the policies are compared seed by seed (paired): median paired difference with a
bootstrap 95 % interval, the number of seeds in which the policy did better, and the Wilcoxon
signed-rank test.

    .venv/Scripts/python experiments/guard_policy_study.py              # 20 seeds x 3 policies
    .venv/Scripts/python experiments/guard_policy_study.py --seeds 4    # quick check
Outputs: data/sim/guard_policy_study/{runs.csv,traces.csv,summary.json} (traces: the first seed).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
FLIGHT = REPO / "data" / "sim" / "decision_closed_loop" / "identification_flight"
CAL = REPO / "data" / "sim" / "calibration_001"
OUT = REPO / "data" / "sim" / "guard_policy_study"
POLICIES = ("none", "hold", "slow")
LIMIT_DEG = 15.0
MASS_G, LENGTH_M = 6.5, 0.30
TARGET = (1.0, 0.0, 1.0)
HOVER_S = 15.0
AFTER_S = 8.0
ARRIVE_TOL_M = 0.10
DT = 0.02  # telemetry / scoring step (50 Hz, as SwingSim's runner)


def identified_params():
    """The twin's identification of the stored 6.5 g / 0.30 m flight (live-filter parameters)."""
    from swingsim.twin import live_params_from
    from twin_core.identification.mass import calibrate_thrust
    from twin_core.identification.pipeline import identify_flight
    from twin_core.identification.validation import SCALE_STD_KG
    from twin_core.io_flight import load_flight
    from twin_core.models.params import load_config

    config = load_config(CONFIG)
    cal_logs, cal_meta = load_flight(CAL)
    t0 = float(cal_meta.get("protocol_t0_cf_s", 0.0))
    (w0, w1), = cal_meta["protocol"]["windows"]["mass"]
    cal = calibrate_thrust(cal_logs["mot"], (w0 + t0, w1 + t0), config.vehicle, config.vehicle.mass,
                           SCALE_STD_KG)
    logs, meta = load_flight(FLIGHT)
    res = identify_flight(logs, meta, config, cal)
    return live_params_from(res, config, cal, str(FLIGHT)), res.summary()


def total_swing(theta) -> float:
    if theta is None or theta[0] is None or theta[1] is None:
        return math.nan  # string slack: no swing angle
    tx, ty = (math.tan(math.radians(v)) for v in theta)
    return math.degrees(math.atan(math.hypot(tx, ty)))


def arrival_time(t: np.ndarray, dist: np.ndarray, tol: float = ARRIVE_TOL_M) -> float:
    """First time from which the drone stays within ``tol`` of the target (inf: never)."""
    far = np.where(dist > tol)[0]
    if not len(far):
        return float(t[0])
    if far[-1] + 1 >= len(t):
        return math.inf
    return float(t[far[-1] + 1])


def fly(args) -> dict:
    """One flight: returns the scores of one (policy, seed, move time), and its time series under
    ``trace`` when ``keep_trace``."""
    policy, seed, move_s, params_dict, keep_trace = args
    from swingsim.session import SimSession
    from swingsim.twin import attach
    from twin_core.estimation import LiveParams

    with tempfile.TemporaryDirectory() as tmp:
        s = SimSession(CONFIG, Path(tmp), noise="assumed_inflight")
        attach(s)
        s.sim.opt = replace(s.sim.opt, seed=int(seed))
        s.handle({"cmd": "reset"})  # rebuilds the sensors with this seed
        s.handle({"cmd": "set_payload", "mass_g": MASS_G, "length_m": LENGTH_M})
        s.live.set_params(LiveParams.from_dict(params_dict))
        if policy == "none":
            s.handle({"cmd": "set_guard", "enabled": False})
        else:
            s.handle({"cmd": "set_guard", "enabled": True, "limit_deg": LIMIT_DEG, "action": policy})

        def run(seconds):
            out = []
            for _ in range(int(round(seconds / DT))):
                s.sim.run(DT)
                out.append(s.telemetry())
            return out

        s.sim.run(0.3)
        s.handle({"cmd": "arm"})
        s.sim.run(0.6)
        s.handle({"cmd": "takeoff", "height": TARGET[2], "duration": 2.5})
        hover = run(2.5 + HOVER_S)
        ambient_at_move = hover[-1]["twin_live"]["guard"].get("ambient_deg")
        t_move = s.sim.t
        s.handle({"cmd": "go_to", "x": TARGET[0], "y": TARGET[1], "z": TARGET[2], "duration": move_s})
        msgs = run(move_s + AFTER_S)
        g = msgs[-1]["twin_live"]["guard"]
        actions = [c for c in s.sim.command_log if c.get("source") == "twin"]
    t = np.array([m["t"] for m in msgs]) - t_move
    sw = np.array([total_swing(m["swing"]["theta_deg"]) for m in msgs])
    pos = np.array([m["state"]["pos"] for m in msgs])
    dist = np.hypot(pos[:, 0] - TARGET[0], pos[:, 1] - TARGET[1])
    arrive = arrival_time(t, dist)
    hover_sw = np.array([total_swing(m["swing"]["theta_deg"]) for m in hover[-int(5 / DT):]])
    t_acts = [c["t_cf_ms"] / 1000.0 - t_move for c in actions]
    out = {"policy": policy, "seed": seed, "move_s": move_s,
           "peak_swing_deg": float(np.nanmax(sw)),
           "time_above_limit_s": float(np.sum(sw > LIMIT_DEG) * DT),
           "arrive_s": arrive, "final_error_m": float(dist[-1]),
           "final_z_m": float(pos[-1, 2]), "slack_fraction": float(np.mean(np.isnan(sw))),
           "guard_actions": len(actions), "action_types": ",".join(c["type"] for c in actions),
           "first_action_s": t_acts[0] if t_acts else math.nan,
           "ambient_at_move_deg": ambient_at_move, "ambient_end_deg": g.get("ambient_deg"),
           "hover_peak_swing_deg": float(np.nanmax(hover_sw))}
    if keep_trace:
        out["trace"] = {"t": t.tolist(), "swing_deg": sw.tolist(), "x": pos[:, 0].tolist(),
                        "metric_deg": [m["twin_live"]["guard"]["metric_deg"] for m in msgs],
                        "t_actions": t_acts}
    return out


def paired(df: pd.DataFrame, n_boot: int = 10_000) -> dict:
    """Each policy against ``none``, seed by seed (same seeds, same flight until the first action)."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(0)
    out = {}
    for move_s, g in df.groupby("move_s"):
        base = g[g.policy == "none"].set_index("seed")
        for policy in ("hold", "slow"):
            p = g[g.policy == policy].set_index("seed").loc[base.index]
            d = (p.peak_swing_deg - base.peak_swing_deg).to_numpy()
            boot = np.median(rng.choice(d, size=(n_boot, len(d))), axis=1)
            acted = p.guard_actions.to_numpy() > 0
            nz = d[d != 0]
            both = np.isfinite(p.arrive_s.to_numpy()) & np.isfinite(base.arrive_s.to_numpy())
            out[f"{move_s:g}s/{policy}-none"] = {
                "n_seeds": int(len(d)), "n_acted": int(acted.sum()),
                "peak_swing_diff_deg_median": float(np.median(d)),
                "peak_swing_diff_deg_ci95": [float(np.percentile(boot, 2.5)),
                                             float(np.percentile(boot, 97.5))],
                "peak_swing_diff_deg_median_acted": float(np.median(d[acted])) if acted.any()
                else math.nan,
                "seeds_lower_peak": int(np.sum(d < 0)), "seeds_higher_peak": int(np.sum(d > 0)),
                "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) >= 6 else math.nan,
                "arrive_diff_s_median_both_arrived": float(np.median(
                    p.arrive_s.to_numpy()[both] - base.arrive_s.to_numpy()[both])) if both.any()
                else math.nan,
                "arrived_policy": int(np.isfinite(p.arrive_s).sum()),
                "arrived_none": int(np.isfinite(base.arrive_s).sum())}
    return out


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for (move_s, policy), g in df.groupby(["move_s", "policy"]):
        key = f"{move_s:g}s/{policy}"
        out[key] = {"n": int(len(g)),
                    "peak_swing_deg_median": float(g.peak_swing_deg.median()),
                    "peak_swing_deg_p90": float(g.peak_swing_deg.quantile(0.9)),
                    "time_above_limit_s_mean": float(g.time_above_limit_s.mean()),
                    # runs that never arrive have arrive_s = inf: report the share that arrived
                    # and order statistics that stay defined with inf values
                    "arrived_fraction": float(np.mean(np.isfinite(g.arrive_s))),
                    "arrive_s_median": float(np.quantile(g.arrive_s, 0.5, method="higher")),
                    "arrive_s_p90": float(np.quantile(g.arrive_s, 0.9, method="higher")),
                    "final_error_m_median": float(g.final_error_m.median()),
                    "guard_actions_mean": float(g.guard_actions.mean()),
                    "first_action_s_median": float(g.first_action_s.median()),
                    "ambient_at_move_deg_median": float(g.ambient_at_move_deg.median()),
                    "ambient_end_deg_max": float(g.ambient_end_deg.max()),
                    "slack_fraction_mean": float(g.slack_fraction.mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--move-times", type=float, nargs="+", default=[1.5, 2.0])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    params, ident = identified_params()
    print(f"identified: {ident['payload_mass_g']:.2f} g, L = {ident['length_m']:.4f} m")
    jobs = [(p, 1000 + k, mv, params.to_dict(), k == 0) for mv in args.move_times
            for k in range(args.seeds) for p in POLICIES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(fly, jobs))
    traces = []
    for r in rows:
        tr = r.pop("trace", None)
        if tr is not None:
            n = len(tr["t"])
            traces.append(pd.DataFrame({"policy": [r["policy"]] * n, "seed": r["seed"],
                                        "move_s": r["move_s"], "t": tr["t"],
                                        "swing_deg": tr["swing_deg"], "x": tr["x"],
                                        "metric_deg": tr["metric_deg"]}))
            r["t_actions"] = ";".join(f"{v:.3f}" for v in tr["t_actions"])
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "runs.csv", index=False)
    pd.concat(traces).to_csv(OUT / "traces.csv", index=False)
    summary = {"limit_deg": LIMIT_DEG, "payload": {"mass_g": MASS_G, "length_m": LENGTH_M},
               "identified": {k: ident[k] for k in ("payload_mass_g", "length_m")},
               "seeds": args.seeds, "move_times_s": args.move_times, "target": TARGET,
               "hover_s": HOVER_S, "results": summarize(df), "paired": paired(df)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"results": summary["results"], "paired": summary["paired"]}, indent=1))


if __name__ == "__main__":
    main()
