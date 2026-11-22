"""Virtual lab: fly protocols on the closed-loop model, design the identification manoeuvre,
and produce the "what you should see in the lab" figure and summary."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.models.params import GRAVITY, ModelConfig, load_config
from twin_core.protocol import FlightProtocol, GoTo, HoldFor, nudge_protocol
from twin_core.sensors.log_schema import to_si
from twin_core.sim.simulator import FlightSimulator, SimOptions, SimResult


def run_protocol(config: ModelConfig, protocol: FlightProtocol,
                 options: SimOptions | None = None) -> SimResult:
    sim = FlightSimulator(config, options)
    sim.reset(position=protocol.start)
    return sim.run(protocol, protocol.duration)


# ------------------------------------------------------------------ manoeuvre design
def _design_point(args) -> dict:
    config_path, distance, move_time, height = args
    config = load_config(config_path)
    proto = FlightProtocol("design", (0.0, 0.0, height), [
        HoldFor(0.5, "hold"), GoTo((distance, 0.0, height), move_time, "nudge"),
        HoldFor(4.0, "free_swing")])
    res = run_protocol(config, proto)
    tr = res.truth
    imu = to_si("imu", res.logs["imu"])
    return {
        "distance_m": distance,
        "move_time_s": move_time,
        "peak_cmd_accel": proto.max_acceleration,
        "peak_swing_deg": float(np.degrees(np.abs(tr.theta_x).max())),
        "peak_lateral_f_g": float(np.abs(imu.f_bx).max() / GRAVITY),
        "min_tension_ratio": res.min_tension / (config.payload.mass * GRAVITY),
        "capped_ticks": res.capped_ticks,
        "overshoot_m": float(tr.x.max() - distance),
    }


def design_nudge(config_path, distances, move_times, height=1.0, workers=None) -> pd.DataFrame:
    """Fly every (distance, move time) candidate on the noise-free model, in parallel."""
    jobs = [(str(config_path), d, t, height) for d in distances for t in move_times]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_design_point, jobs))
    return pd.DataFrame(rows)


def screen_designs(table: pd.DataFrame, a_max=2.0, swing_max_deg=15.0,
                   min_tension_ratio=0.3) -> pd.DataFrame:
    """Noise-free screen: candidates that respect every limit, largest swing first."""
    ok = table[(table.peak_cmd_accel <= a_max) & (table.peak_swing_deg <= swing_max_deg)
               & (table.min_tension_ratio >= min_tension_ratio) & (table.capped_ticks == 0)]
    return ok.sort_values(["peak_swing_deg", "move_time_s"], ascending=[False, True])


def choose_design(table: pd.DataFrame, **limits) -> pd.Series:
    """Largest-swing candidate of the noise-free screen."""
    ok = screen_designs(table, **limits)
    if ok.empty:
        raise ValueError("no candidate satisfies the limits")
    return ok.iloc[0]


def _robust_point(args) -> dict:
    config_path, distance, move_time, noise, seed = args
    config = load_config(config_path)
    protocol = nudge_protocol(distance, move_time)
    res = run_protocol(config, protocol, SimOptions(noise=noise, seed=seed))
    return {"distance_m": distance, "move_time_s": move_time, "seed": seed,
            "peak_swing_deg": float(np.degrees(np.abs(res.truth.theta_x).max())),
            "min_tension_ratio": res.min_tension / (config.payload.mass * GRAVITY),
            "capped_ticks": res.capped_ticks}


def robust_design(config_path, screened: pd.DataFrame, noise, seeds=range(8),
                  swing_limit_deg=15.0, quantile=0.95, max_candidates=6, workers=None):
    """Fly the full protocol for the best screened candidates under sensor noise (Monte Carlo
    over ``seeds``) and return the largest nudge whose ``quantile`` of peak swing stays below
    ``swing_limit_deg`` with a taut cable and no motor cap. Returns (chosen row, all runs)."""
    cands = screened.head(max_candidates)
    jobs = [(str(config_path), float(r.distance_m), float(r.move_time_s), noise, int(s))
            for r in cands.itertuples() for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = pd.DataFrame(list(pool.map(_robust_point, jobs)))
    stats = runs.groupby(["distance_m", "move_time_s"], sort=False).agg(
        p_swing=("peak_swing_deg", lambda v: float(np.quantile(v, quantile))),
        max_swing=("peak_swing_deg", "max"), min_tension_ratio=("min_tension_ratio", "min"),
        capped=("capped_ticks", "max")).reset_index()
    return select_robust(stats, swing_limit_deg), runs, stats


def select_robust(stats: pd.DataFrame, swing_limit_deg=15.0) -> pd.Series:
    """First candidate (stats keep the screen's largest-swing-first order) whose swing quantile
    is within the limit, with a taut cable and no motor cap in every run."""
    ok = stats[(stats.p_swing <= swing_limit_deg) & (stats.min_tension_ratio >= 0.3)
               & (stats.capped == 0)]
    if ok.empty:
        raise ValueError("no screened candidate is robust to the sensor noise")
    return ok.iloc[0]


# ------------------------------------------------------------------ summary and figure
def summarize(result: SimResult, protocol: FlightProtocol, config: ModelConfig) -> dict:
    tr = result.truth
    mot = to_si("mot", result.logs["mot"])
    imu = to_si("imu", result.logs["imu"])
    (m0, m1), = protocol.windows("mass")
    in_mass = (mot.index >= m0) & (mot.index < m1)
    rpm_cols = ["omega_1", "omega_2", "omega_3", "omega_4"]
    swing_t0 = protocol.windows("free_swing")[0][0]
    after = imu.index >= protocol.windows("nudge")[0][0]
    return {
        "protocol": protocol.name,
        "duration_s": protocol.duration,
        "peak_cmd_accel_mps2": protocol.max_acceleration,
        "true_peak_swing_deg": float(np.degrees(np.abs(tr.theta_x).max())),
        "true_swing_at_window_start_deg": float(np.degrees(
            np.abs(tr.theta_x[tr.index >= swing_t0].iloc[:5]).max())),
        "hover_rpm_mean": float(mot.loc[in_mass, rpm_cols].mean().mean() * 60 / (2 * np.pi)),
        "logged_acc_x_std_in_mass_window_g": float(imu.f_bx[(imu.index >= m0) &
                                                            (imu.index < m1)].std() / GRAVITY),
        "logged_peak_acc_x_after_nudge_g": float(np.abs(imu.f_bx[after]).max() / GRAVITY),
        "min_tension_N": result.min_tension,
        "payload_weight_N": config.payload.mass * GRAVITY,
        "capped_ticks": result.capped_ticks,
    }


def plot_expected(result: SimResult, protocol: FlightProtocol, path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = result.truth
    imu = to_si("imu", result.logs["imu"])
    mot = to_si("mot", result.logs["mot"])
    kin = to_si("kin", result.logs["kin"])
    colors = {"settle": "#eeeeee", "mass": "#d9ecff", "nudge": "#ffe3c4", "free_swing": "#dff5df"}

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for ax in axes:
        for seg in protocol.segments:
            ax.axvspan(seg.t0, seg.t1, color=colors.get(seg.step.purpose, "white"), lw=0)
    axes[0].plot(kin.index, kin.x, ".", ms=2, color="0.5", label="logged stateEstimate.x")
    axes[0].plot(tr.index, tr.setpoint_x, "--", color="k", lw=1, label="setpoint (go_to)")
    axes[0].plot(tr.index, tr.x, color="C0", lw=1.5, label="true x")
    axes[0].set_ylabel("x (m)")
    axes[1].plot(imu.index, imu.f_bx / GRAVITY, color="C1", lw=0.8, label="logged acc.x")
    axes[1].set_ylabel("acc.x (g)")
    for i in range(4):
        axes[2].plot(mot.index, mot[f"omega_{i + 1}"] * 60 / (2 * np.pi), lw=0.8,
                     label=f"motor.m{i + 1}_rpm")
    axes[2].set_ylabel("rotor speed (rpm)")
    axes[3].plot(tr.index, np.degrees(tr.theta_x), color="C2", lw=1.5,
                 label="true swing angle (camera in the lab)")
    axes[3].set_ylabel("swing (deg)")
    axes[3].set_xlabel("time (s)")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, [f"window: {k}" for k in colors], loc="lower center", ncol=4,
               fontsize=9, frameon=False)
    fig.suptitle(f"Expected lab result (simulation, not hardware data): {protocol.name}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def meta_for(config: ModelConfig, protocol: FlightProtocol, options: SimOptions,
             config_path: str | Path) -> dict:
    return {
        "source": "simulation",
        "protocol_t0_cf_s": 0.0,  # protocol time 0 on the Crazyflie clock (simulation starts at 0)
        "config_file": str(config_path),
        "vehicle": asdict(config.vehicle),
        "payload": asdict(config.payload) if config.payload else None,
        "options": asdict(options),
        "protocol": {"name": protocol.name, "start": protocol.start,
                     "commands": protocol.cflib_commands(),
                     "windows": {p: protocol.windows(p) for p in
                                 ("settle", "mass", "nudge", "free_swing")}},
    }
