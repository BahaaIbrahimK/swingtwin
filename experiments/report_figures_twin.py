"""Final-report figures of the twin: the identification flight, the identification and its
Monte Carlo, the live twin, the closed-loop swing mode and the thrust margin.

Every number comes from stored data under data/sim or from a run of the project's own code
(nothing is typed in). Figures go to <Project>/report/figures as PDF + PNG (report_style.save).

    fig_flight_overview         one virtual identification flight (data/sim/virtual_nudge_001)
    fig_frequency_ratio         closed-loop swing mode vs the textbook ones (trade-study designs)
    fig_identification_example  the twin's reconstruction of the hidden swing + m_p, L vs truth
    fig_identification_mc       the 20-case identification Monte Carlo (coverage, RMS error)
    fig_live_twin               the live swing filter on a new noisy flight, and its NIS test
    fig_thrust_margin           thrust-to-weight vs payload mass (GO / NO-GO rule)
    fig_guard_policy            swing guard: no guard vs hold vs slow down (stored policy study)

Run from the repository root:
    .venv/Scripts/python experiments/report_figures_twin.py
    .venv/Scripts/python experiments/report_figures_twin.py --only fig_thrust_margin fig_live_twin

fig_identification_example re-runs experiments/identify_flight.py's identification in-process
(~15 s); fig_live_twin simulates the three noisy flights of tests/test_live_estimator.py
(calibration, identification, tracking; ~40 s with 2 workers) and replays the tracking flight
row by row through the live estimator. Nothing is written into data/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_style import COLORS, FULL, HALF, OUT, apply, panel_label, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (report_style selected the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from twin_core.decision.decide import F_MAX_N, N_MIN, ThrustMargin  # noqa: E402
from twin_core.identification.mass import RPM_COLS, calibrate_thrust  # noqa: E402
from twin_core.identification.pipeline import identify_flight  # noqa: E402
from twin_core.identification.validation import SCALE_STD_KG  # noqa: E402
from twin_core.io_flight import load_flight  # noqa: E402
from twin_core.models.params import GRAVITY, load_config  # noqa: E402
from twin_core.sensors.log_schema import to_si  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
SIM = REPO / "data" / "sim"
FLIGHT = SIM / "virtual_nudge_001"
CALIBRATION = SIM / "calibration_001"
MC_DIR = SIM / "identification_monte_carlo"
CASES_DIR = SIM / "decision_trade_study" / "cases"

Z95 = 1.96
RAD_S_TO_KRPM = 60.0 / (2.0 * math.pi) / 1000.0

# protocol windows: label and tint (light shading behind the curves)
PHASES = {
    "settle": ("settle", COLORS["grey"], 0.10),
    "mass": ("mass window", COLORS["teal"], 0.13),
    "nudge": ("nudge", COLORS["orange"], 0.22),
    "free_swing": ("free swing", COLORS["green"], 0.07),
}


# ====================================================================== shared helpers
def flight_phases(meta: dict) -> list[tuple[str, float, float]]:
    """Protocol windows of a stored flight on the Crazyflie clock, in time order:
    (purpose, t0, t1) with t = protocol time + protocol_t0_cf_s (0 in simulation)."""
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    rows = [(p, a + t0, b + t0) for p, ws in meta["protocol"]["windows"].items() for a, b in ws]
    return sorted(rows, key=lambda r: r[1])


def shade(ax, spans, alpha_scale: float = 1.0) -> None:
    for purpose, a, b in spans:
        _, color, alpha = PHASES.get(purpose, (purpose, COLORS["light"], 0.1))
        ax.axvspan(a, b, color=color, alpha=alpha * alpha_scale, lw=0, zorder=0)


def window_mean_rpm(mot_raw: pd.DataFrame, window: tuple[float, float]) -> float:
    """Mean of the four logged rotor speeds (rpm) in [t0, t1) of the Crazyflie clock."""
    si = to_si("mot", mot_raw)
    sel = (si.index >= window[0]) & (si.index < window[1])
    return float(si.loc[sel, RPM_COLS].dropna().to_numpy().mean() * 60.0 / (2.0 * math.pi))


def band(ax, t, mean, std, label_mean, label_band, lw=1.1):
    ax.fill_between(t, mean - 2 * std, mean + 2 * std, color=COLORS["band"], alpha=0.20, lw=0,
                    label=label_band)
    ax.plot(t, mean, color=COLORS["twin"], lw=lw, label=label_mean)


def truth_line(ax, t, y, label="hidden truth", lw=0.9):
    ax.plot(t, y, color=COLORS["truth"], lw=lw, ls=(0, (4, 2)), label=label)


# ====================================================================== A1: flight overview
def flight_overview_data() -> dict:
    logs, meta, truth = load_flight(FLIGHT, with_truth=True)
    cal_logs, cal_meta = load_flight(CALIBRATION)
    phases = flight_phases(meta)
    (mass_w,) = [(a, b) for p, a, b in phases if p == "mass"]
    (cal_w,) = [(a, b) for p, a, b in flight_phases(cal_meta) if p == "mass"]
    return {
        "logs": logs, "meta": meta, "truth": truth, "phases": phases,
        "t0_cf_s": float(meta.get("protocol_t0_cf_s", 0.0)),
        "hover_rpm_payload": window_mean_rpm(logs["mot"], mass_w),
        "hover_rpm_no_payload": window_mean_rpm(cal_logs["mot"], cal_w),
        "payload_mass_g": 1e3 * meta["payload"]["mass"],
        "cable_length_m": meta["payload"]["cable_length"],
    }


def fig_flight_overview() -> dict:
    d = flight_overview_data()
    logs, truth, phases = d["logs"], d["truth"], d["phases"]
    kin = to_si("kin", logs["kin"])
    mot = to_si("mot", logs["mot"])

    fig, axes = plt.subplots(4, 1, figsize=(FULL, 5.3), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 0.8, 1.0, 1.1], "hspace": 0.16})
    for ax in axes:
        shade(ax, phases)

    # phase names above the top panel
    ax = axes[0]
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for purpose, a, b in phases:
        ax.text(0.5 * (a + b), 1.03, PHASES.get(purpose, (purpose,))[0], transform=tr,
                ha="center", va="bottom", fontsize=7, color="#444444")

    est_style = dict(color=COLORS["teal"], lw=0.6, alpha=0.9)
    sp_style = dict(color=COLORS["grey"], lw=1.0)
    # (a) x
    ax.plot(truth.index, truth.setpoint_x, **sp_style, label="setpoint (go_to)")
    ax.plot(kin.index, kin.x, **est_style, label="logged estimate")
    truth_line(ax, truth.index, truth.x, label="true (hidden)")
    ax.set_ylabel("x (m)")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 0.98), handlelength=1.8,
              columnspacing=1.2, borderaxespad=0.2)
    ax.set_ylim(-0.12, 0.47)
    panel_label(ax, "(a)", y=1.0)
    # (b) z
    ax = axes[1]
    ax.plot(truth.index, truth.setpoint_z, **sp_style)
    ax.plot(kin.index, kin.z, **est_style)
    truth_line(ax, truth.index, truth.z)
    ax.set_ylabel("z (m)")
    panel_label(ax, "(b)", y=1.0)
    # (c) rotor speeds: the mass fingerprint
    ax = axes[2]
    krpm = mot[RPM_COLS] * RAD_S_TO_KRPM
    for c in RPM_COLS:
        ax.plot(krpm.index, krpm[c], color=COLORS["light"], lw=0.5)
    ax.plot(krpm.index, krpm.mean(axis=1), color=COLORS["teal"], lw=0.8,
            label="mean of the 4 rotors (grey: each rotor)")
    ref = d["hover_rpm_no_payload"] / 1000.0
    ax.axhline(ref, color=COLORS["grey"], lw=1.0, ls=(0, (1, 1.5)))
    t_end = truth.index[-1]
    ax.text(t_end, ref + 0.07, f"same drone without payload (calibration hover): {ref:.2f} krpm",
            ha="right", va="bottom", fontsize=7, color="#444444")
    (mw,) = [(a, b) for p, a, b in phases if p == "mass"]
    hov = d["hover_rpm_payload"] / 1000.0
    ax.plot(mw, [hov, hov], color=COLORS["truth"], lw=1.3, solid_capstyle="butt")
    ax.text(0.5 * (mw[0] + mw[1]), hov - 0.50, f"mean {hov:.2f} krpm\n"
            f"({d['payload_mass_g']:g} g payload)", ha="center", va="top", fontsize=7,
            color="#222222", linespacing=1.15)
    ax.set_ylim(ref - 0.25, krpm.max().max() + 0.15)
    ax.set_ylabel("rotor speed\n(krpm)")
    ax.legend(loc="lower left", borderaxespad=0.2, bbox_to_anchor=(0.0, 0.17))
    panel_label(ax, "(c)", y=1.0)
    # (d) the hidden swing
    ax = axes[3]
    ax.axhline(0, color=COLORS["grey"], lw=0.5)
    ax.plot(truth.index, np.degrees(truth.theta_y), color=COLORS["grey"], lw=0.8,
            label=r"$\theta_y$ (hidden truth)")
    ax.plot(truth.index, np.degrees(truth.theta_x), color=COLORS["truth"], lw=1.0,
            label=r"$\theta_x$ (hidden truth)")
    ax.set_ylabel("cable angle (°)")
    ax.set_xlabel(f"time on the Crazyflie clock (s); the protocol starts at {d['t0_cf_s']:g} s")
    ax.legend(loc="upper left", ncol=2, borderaxespad=0.2)
    lim = 1.15 * float(np.degrees(np.abs(truth[["theta_x", "theta_y"]]).max().max()))
    ax.set_ylim(-lim, lim * 1.25)
    ax.set_xlim(truth.index[0] - 0.01, t_end)
    panel_label(ax, "(d)", y=1.0)
    fig.align_ylabels(axes)
    save(fig, "fig_flight_overview")
    peak = {ax_: float(np.degrees(np.abs(truth[f"theta_{ax_}"]).max())) for ax_ in "xy"}
    return {"phases": phases, "hover_rpm_payload": d["hover_rpm_payload"],
            "hover_rpm_no_payload": d["hover_rpm_no_payload"],
            "true_peak_theta_deg": peak, "true_z_range_m": (float(truth.z.min()), float(truth.z.max())),
            "true_x_max_m": float(truth.x.max())}


# ====================================================================== A2: frequency ratio
def frequency_table(cases_dir: Path = CASES_DIR) -> pd.DataFrame:
    """Per D = 1 m trade-study case: the three stored shaper designs as omega / sqrt(g/L) and zeta."""
    rows = []
    for f in sorted(cases_dir.glob("m*_D1m.json")):
        d = json.loads(f.read_text())
        w_pivot = math.sqrt(GRAVITY / d["length"])
        ds = d["designs"]
        rows.append({
            "case": d["case"], "mass_g": 1e3 * d["mass"], "length_m": d["length"],
            "go": bool(d["thrust"]["ok"]),
            "ratio_closed_loop": ds["closed_loop"]["omega_n_rad_s"] / w_pivot,
            "ratio_free_support": ds["free_support"]["omega_n_rad_s"] / w_pivot,
            "ratio_ruler": ds["ruler"]["omega_n_rad_s"] / w_pivot,
            "zeta_closed_loop": ds["closed_loop"]["zeta"],
            "zeta_free_support": ds["free_support"]["zeta"],
            "zeta_ruler": ds["ruler"]["zeta"],
        })
    return pd.DataFrame(rows).sort_values(["mass_g", "length_m"]).reset_index(drop=True)


def fig_frequency_ratio() -> dict:
    t = frequency_table()
    masses = sorted(t.mass_g.unique())
    gap = 1.0
    xpos, x = [], 0.0
    for i, r in t.iterrows():
        if i and r.mass_g != t.mass_g[i - 1]:
            x += gap
        xpos.append(x)
        x += 1.0
    t["x"] = xpos

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"wspace": 0.32})
    for ax, key, ylab in ((a1, "ratio", r"$\omega_n\,/\,\sqrt{g/L}$"),
                          (a2, "zeta", r"damping ratio $\zeta$")):
        ref = t[f"{key}_ruler"].iloc[0]
        ax.axhline(ref, color=COLORS["ruler"], lw=1.2, ls=(0, (4, 2)), zorder=1)
        for m in masses:
            g = t[t.mass_g == m]
            ax.plot(g.x, g[f"{key}_free_support"], color=COLORS["formula"], lw=0.7, zorder=2)
            ax.plot(g.x, g[f"{key}_closed_loop"], color=COLORS["twin"], lw=0.7, zorder=2)
        ax.plot(t.x, t[f"{key}_free_support"], "D", ms=4.2, mfc="white", mec=COLORS["formula"],
                mew=1.1, ls="none", zorder=3)
        ax.plot(t.x, t[f"{key}_closed_loop"], "o", ms=4.6, color=COLORS["twin"], ls="none",
                zorder=4)
        ax.set_xticks(t.x)
        ax.set_xticklabels([f"{L:.1f}" for L in t.length_m])
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylab)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for m in masses:
            g = t[t.mass_g == m]
            label = f"{m:g} g" + ("" if g.go.all() else " (NO-GO)")
            ax.text(g.x.mean(), -0.125, label, transform=tr, ha="center", va="top", fontsize=7.5)
        ax.text(-0.01, -0.035, "L (m)", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xlim(t.x.min() - 0.6, t.x.max() + 0.6)
    a1.text(t.x.max() + 0.5, t.ratio_ruler.iloc[0] - 0.006, r"fixed pivot $\sqrt{g/L}$ (ruler)",
            ha="right", va="top", fontsize=7, color="#444444")
    a1.set_ylim(0.98, max(t.ratio_closed_loop.max(), t.ratio_free_support.max()) + 0.03)
    a2.set_ylim(-0.01, t.zeta_closed_loop.max() * 1.15)
    handles = [Line2D([], [], marker="o", color=COLORS["twin"], lw=0.7, ms=4.6,
                      label="closed loop (fitted to the twin's free swing)"),
               Line2D([], [], marker="D", color=COLORS["formula"], mfc="white", lw=0.7, ms=4.2,
                      label=r"free support $\sqrt{g(1+\mu)/L}$"),
               Line2D([], [], color=COLORS["ruler"], lw=1.2, ls=(0, (4, 2)),
                      label=r"fixed pivot $\sqrt{g/L}$")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06),
               handlelength=2.0, columnspacing=1.6)
    panel_label(a1, "(a)")
    panel_label(a2, "(b)")
    save(fig, "fig_frequency_ratio")
    return {"table": t.drop(columns="x")}


# ====================================================================== A3: identification
def identify_virtual():
    """experiments/identify_flight.py's default run, in-process (nothing is written):
    thrust calibration from data/sim/calibration_001, identification of virtual_nudge_001."""
    config = load_config(CONFIG)
    m_q = config.vehicle.mass
    cal_logs, cal_meta = load_flight(CALIBRATION)
    t0 = float(cal_meta.get("protocol_t0_cf_s", 0.0))
    (w0, w1), = cal_meta["protocol"]["windows"]["mass"]
    calibration = calibrate_thrust(cal_logs["mot"], (w0 + t0, w1 + t0), config.vehicle, m_q,
                                   SCALE_STD_KG)
    logs, meta, truth = load_flight(FLIGHT, with_truth=True)
    result = identify_flight(logs, meta, config, calibration)
    return result, meta, truth, calibration


def reconstruction_metrics(rec: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """RMS error and share inside +/-2 sigma of the smoothed swing, per axis, over the whole
    reconstruction (same error definition as identify_flight.py's validation block)."""
    out = {}
    for ax in "xy":
        th = np.interp(rec.index, truth.index, truth[f"theta_{ax}"])
        err = rec[f"theta_{ax}"].to_numpy() - th
        out[ax] = {"rms_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
                   "inside_2sigma": float(np.mean(np.abs(err) < 2 * rec[f"theta_{ax}_std"].to_numpy())),
                   "peak_true_deg": float(np.degrees(np.max(np.abs(th))))}
    return out


def identification_numbers(result, meta) -> dict:
    s = result.summary()
    m_lo, m_hi = result.mass.interval(Z95)
    return {
        "mass_g": s["payload_mass_g"], "mass_std_g": s["payload_mass_std_g"],
        "mass_95_g": (1e3 * m_lo, 1e3 * m_hi),
        "length_m": s["length_m"], "length_std_m": s["length_std_m"],
        "length_95_m": tuple(s["length_95_m"]),
        "true_mass_g": 1e3 * meta["payload"]["mass"],
        "true_length_m": meta["payload"]["cable_length"],
        "free_support_hz": s["free_support_frequency_hz"],
        "damping_per_s": s["swing_damping_per_s"], "damping_std_per_s": s["swing_damping_std_per_s"],
    }


def fig_identification_example() -> dict:
    result, meta, truth, calibration = identify_virtual()
    rec = result.reconstruction
    num = identification_numbers(result, meta)
    met = reconstruction_metrics(rec, truth)
    phases = flight_phases(meta)
    nudges = [(a, b) for p, a, b in phases if p == "nudge"]
    t_lo, t_hi = nudges[0][0] - 0.5, rec.index[-1]
    zoom = (rec.index >= t_lo) & (rec.index <= t_hi)
    tz = (truth.index >= t_lo) & (truth.index <= t_hi)

    fig = plt.figure(figsize=(FULL, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.0], wspace=0.22)
    gl = gs[0, 0].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.12)
    gr = gs[0, 1].subgridspec(2, 1, hspace=0.95)
    a1 = fig.add_subplot(gl[0])
    a2 = fig.add_subplot(gl[1], sharex=a1)
    spans = [p for p in phases if p[0] in ("nudge", "free_swing")]
    th = np.degrees(rec.loc[zoom, "theta_x"])
    sd = np.degrees(rec.loc[zoom, "theta_x_std"])
    # (a) the swing toward +x: estimate, band, truth
    shade(a1, spans, 0.8)
    tr = blended_transform_factory(a1.transData, a1.transAxes)
    for purpose, a, b in spans:
        if b > t_lo:
            a1.text(0.5 * (max(a, t_lo) + b), 1.02, PHASES[purpose][0], transform=tr,
                    ha="center", va="bottom", fontsize=7, color="#444444")
    band(a1, th.index, th, sd, "twin estimate", r"$\pm 2\sigma$")
    truth_line(a1, truth.index[tz], np.degrees(truth.loc[tz, "theta_x"]))
    a1.set_ylabel(r"$\theta_x$ (°)")
    lim = 1.1 * float(np.degrees(np.abs(truth.loc[tz, "theta_x"])).max())
    a1.set_ylim(-lim, lim * 1.32)
    h, lab = a1.get_legend_handles_labels()
    a1.legend([h[1], h[0], h[2]], [lab[1], lab[0], lab[2]], loc="upper right", ncol=3,
              borderaxespad=0.1, handlelength=1.8)
    a1.tick_params(labelbottom=False)
    panel_label(a1, "(a)")
    # (b) the error against the hidden truth, with the twin's own +/-2 sigma
    shade(a2, spans, 0.8)
    err = th.to_numpy() - np.degrees(np.interp(th.index, truth.index, truth.theta_x))
    a2.fill_between(th.index, -2 * sd, 2 * sd, color=COLORS["band"], alpha=0.20, lw=0,
                    label=r"twin's $\pm 2\sigma$")
    a2.axhline(0, color=COLORS["truth"], lw=0.6)
    a2.plot(th.index, err, color=COLORS["twin"], lw=0.9, label=r"error $\hat\theta_x - \theta_x$")
    elim = 1.15 * max(float(np.abs(err).max()), float(2 * sd.max()))
    a2.set_ylim(-elim, elim * 1.75)
    a2.set_ylabel("error (°)")
    a2.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    m = met["x"]
    h, lab = a2.get_legend_handles_labels()
    a2.legend([h[1], h[0]], [lab[1], lab[0]], loc="upper left", ncol=2, borderaxespad=0.1,
              handlelength=1.8)
    a2.text(0.995, 0.97, f"{rec.index[0]:.0f}–{rec.index[-1]:.1f} s: RMS {m['rms_deg']:.2f}°,\n"
            f"{100 * m['inside_2sigma']:.1f} % inside $\\pm2\\sigma$",
            transform=a2.transAxes, ha="right", va="top", fontsize=7, color="#333333",
            linespacing=1.2)
    a2.set_xlim(t_lo, t_hi)
    a2.set_xlabel("time on the Crazyflie clock (s)")
    panel_label(a2, "(b)")
    fig.align_ylabels([a1, a2])

    # identified parameters vs truth (95 % intervals)
    specs = [("(c)", r"payload mass $m_p$ (g)", num["mass_g"], num["mass_95_g"],
              num["true_mass_g"], f"{num['mass_g']:.2f} ± {num['mass_std_g']:.2f} g (1σ), 95 %:\n"
              f"{num['mass_95_g'][0]:.2f}–{num['mass_95_g'][1]:.2f}", 0.5),
             ("(d)", r"cable length $L$ (m)", num["length_m"], num["length_95_m"],
              num["true_length_m"], f"{num['length_m']:.4f} m, 95 %:\n"
              f"{num['length_95_m'][0]:.4f}–{num['length_95_m'][1]:.4f}", 0.005)]
    for row, (lab, title, val, (lo, hi), true, text, step) in enumerate(specs):
        ax = fig.add_subplot(gr[row])
        ax.errorbar([val], [0], xerr=[[val - lo], [hi - val]], fmt="o", color=COLORS["twin"],
                    ms=5, capsize=3, lw=1.3)
        ax.axvline(true, color=COLORS["truth"], lw=1.0, ls=(0, (4, 2)))
        half = 1.5 * max(hi - true, true - lo)
        ax.set_xlim(true - half, true + half)
        ax.set_ylim(-1, 1.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MultipleLocator(step))
        ax.set_title(" " + title, fontsize=7.5, pad=3, loc="left")
        ax.text(0.5, 0.97, text, transform=ax.transAxes, ha="center", va="top", fontsize=7,
                linespacing=1.15, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.text(true, -0.55, f"truth {true:g}", ha="center", va="top", fontsize=7,
                color="#333333", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        panel_label(ax, lab, y=1.0)
    save(fig, "fig_identification_example")
    return {"numbers": num, "metrics": met, "zoom_s": (float(t_lo), float(t_hi)),
            "kappa": calibration.kappa}


# ====================================================================== A4: Monte Carlo
def mc_table(mc_dir: Path = MC_DIR) -> pd.DataFrame:
    """cases.csv with the truths and the 95 % intervals (as validation.run_case computes them:
    mass +/- 1.96 sigma; length log-normal L exp(+/- 1.96 sigma_L / L))."""
    t = pd.read_csv(mc_dir / "cases.csv")
    t["mass_true_g"] = t.mass_g - t.mass_error_g
    t["mass_lo_err_g"] = t.mass_error_g - Z95 * t.mass_std_g
    t["mass_hi_err_g"] = t.mass_error_g + Z95 * t.mass_std_g
    t["length_true_m"] = t.length_m / (1.0 + t.length_error_pct / 100.0)
    s = t.length_std_m / t.length_m
    t["length_lo_err_pct"] = 100.0 * (t.length_m * np.exp(-Z95 * s) / t.length_true_m - 1.0)
    t["length_hi_err_pct"] = 100.0 * (t.length_m * np.exp(Z95 * s) / t.length_true_m - 1.0)
    t["mass_covered_recomputed"] = (t.mass_lo_err_g <= 0) & (t.mass_hi_err_g >= 0)
    t["length_covered_recomputed"] = (t.length_lo_err_pct <= 0) & (t.length_hi_err_pct >= 0)
    return t


def mc_stats(t: pd.DataFrame) -> dict:
    return {
        "n_cases": int(len(t)),
        "mass_coverage_95": float(t.mass_covered_95.mean()),
        "mass_covered": int(t.mass_covered_95.sum()),
        "mass_error_g_rms": float(np.sqrt((t.mass_error_g**2).mean())),
        "mass_error_g_mean": float(t.mass_error_g.mean()),
        "length_coverage_95": float(t.length_covered_95.mean()),
        "length_covered": int(t.length_covered_95.sum()),
        "length_error_pct_rms": float(np.sqrt((t.length_error_pct**2).mean())),
        "length_error_pct_mean": float(t.length_error_pct.mean()),
        "theta_rms_deg_mean": float(t.theta_rms_deg.mean()),
        "theta_within_2sigma_mean": float(t.theta_within_2sigma.mean()),
        "true_mass_g": float(t.mass_true_g.mean()),
        "true_length_m": float(t.length_true_m.mean()),
    }


def fig_identification_mc() -> dict:
    t = mc_table()
    st = mc_stats(t)
    y = np.arange(1, len(t) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 3.2), sharey=True,
                                 gridspec_kw={"wspace": 0.20})
    for ax, err, lo, hi, cov, unit, xl in (
            (a1, "mass_error_g", "mass_lo_err_g", "mass_hi_err_g", "mass_covered_95", "g",
             r"payload-mass error $\hat m_p - m_p$ (g)"),
            (a2, "length_error_pct", "length_lo_err_pct", "length_hi_err_pct", "length_covered_95",
             "%", r"length error $\hat L / L - 1$ (%)")):
        ax.axvline(0, color=COLORS["truth"], lw=0.9, zorder=1)
        for ok, color in ((True, COLORS["twin"]), (False, COLORS["limit"])):
            sel = t[cov] == ok
            if not sel.any():
                continue
            e = t.loc[sel, err].to_numpy()
            ax.errorbar(e, y[sel.to_numpy()],
                        xerr=[e - t.loc[sel, lo].to_numpy(), t.loc[sel, hi].to_numpy() - e],
                        fmt="o", ms=3.2, color=color, lw=1.0, capsize=1.8, zorder=3,
                        label="95 % interval contains the truth" if ok else
                        "95 % interval misses the truth")
        n_cov = int(t[cov].sum())
        rms = float(np.sqrt((t[err] ** 2).mean()))
        mean = float(t[err].mean())
        mean_txt = f"{mean:+.2f}".replace("-", "−")
        ax.text(1.0, 1.015, f"coverage {n_cov}/{len(t)} ({100 * n_cov / len(t):.0f} %)\n"
                f"RMS error {rms:.2f} {unit}, mean {mean_txt} {unit}", linespacing=1.25,
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#333333")
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
        span = max(abs(t[lo].min()), abs(t[hi].max()))
        ax.set_xlim(-1.08 * span, 1.08 * span)
    a1.set_ylim(len(t) + 0.8, 0.2)
    a1.set_yticks(y)
    a1.set_yticklabels([str(s) for s in t.seed])
    a1.tick_params(axis="y", labelsize=6.5, length=0)
    a1.set_ylabel("Monte Carlo case (seed)")
    handles, labels = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    for h, lab in zip(h2, l2):
        if lab not in labels:
            handles.append(h)
            labels.append(lab)
    fig.subplots_adjust(top=0.82)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    panel_label(a1, "(a)", y=1.015)
    panel_label(a2, "(b)", x=-0.01, y=1.015)
    save(fig, "fig_identification_mc")
    return st


# ====================================================================== A5: live twin
LIVE_SEEDS = {"cal": 101, "ident": 102, "track": 103}  # as tests/test_live_estimator.py
LIVE_MOVES = {"cal": (), "ident": ((0.25, 0.0, 1.0, 1.2), (0.0, 0.0, 1.0, 1.2)),
              "track": ((0.5, 0.0, 1.0, 1.5), (0.5, 0.5, 1.0, 1.2), (0.0, 0.0, 1.0, 2.0))}
LIVE_HOVER_S = {"cal": 18.0, "ident": 16.0, "track": 16.0}


def _fly_job(name: str) -> tuple[str, dict]:
    """One noisy flight exactly as tests/test_live_estimator.fly flies it."""
    from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE
    from twin_core.sim.crazyflie import CrazyflieSim
    from twin_core.sim.recorder import FlightRecorder
    from twin_core.sim.simulator import SimOptions

    cfg = load_config(CONFIG)
    if name == "cal":
        cfg = cfg.with_payload(None)
    sim = CrazyflieSim(cfg, SimOptions(noise=ASSUMED_INFLIGHT_NOISE, seed=LIVE_SEEDS[name]))
    rec = FlightRecorder(sim)
    sim.run(0.3)
    sim.arm()
    sim.run(0.6)
    sim.takeoff(1.0, 2.5)
    sim.run(2.5 + LIVE_HOVER_S[name])
    for x, y, z, T in LIVE_MOVES[name]:
        sim.go_to(x, y, z, 0.0, T)
        sim.run(T + 7.2)
    sim.land(0.0, 4.0)
    sim.run(6.0)
    rec.stop()
    return name, {"logs": rec.logs(), "truth": rec.truth(), "commands": rec.commands(),
                  "meta": rec.meta(str(CONFIG))}


def live_twin_run(workers: int = 2) -> dict:
    """Calibrate + identify on the first two flights, then feed the tracking flight's log rows
    one at a time (Crazyflie-clock arrival order) to LiveSwingEstimator, recording every
    estimate and the NIS monitor's state right after it (what the telemetry publishes)."""
    from swingsim.twin import live_params_from
    from twin_core.estimation import LiveSwingEstimator, estimates_frame
    from twin_core.estimation.live_swing import rows_in_arrival_order
    from twin_core.identification.windows import detect_windows

    names = list(LIVE_SEEDS)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
            flights = dict(pool.map(_fly_job, names))
    else:
        flights = dict(map(_fly_job, names))
    cfg = load_config(CONFIG)
    cal, ident, track = flights["cal"], flights["ident"], flights["track"]
    cw = detect_windows(cal["logs"]["kin"], cal["commands"])
    calib = calibrate_thrust(cal["logs"]["mot"], cw.hover, cfg.vehicle, cfg.vehicle.mass, 1e-5)
    meta = ident["meta"]
    meta["protocol"]["windows"] = detect_windows(ident["logs"]["kin"],
                                                 ident["commands"]).as_protocol_windows()
    res = identify_flight(ident["logs"], meta, cfg, calib)
    params = live_params_from(res, cfg, calib)

    est = LiveSwingEstimator(params)
    nis_states = []
    finish = est._finish

    def _finish_and_record(e, g):  # the NIS window state right after each grid row
        out = finish(e, g)
        nis_states.append(est.nis.state())
        return out

    est._finish = _finish_and_record
    estimates = []
    for block, row in rows_in_arrival_order(track["logs"]):
        estimates += est.feed(block, row)
    df = estimates_frame(estimates)
    ns = pd.DataFrame(nis_states, index=df.index)
    df["nis_window_mean"] = ns["mean"].astype(float)
    df["nis_lo"] = ns["lo"].astype(float)
    df["nis_hi"] = ns["hi"].astype(float)
    df["nis_consistent"] = ns["consistent"]
    return {"estimates": df, "truth": track["truth"], "commands": track["commands"],
            "params": params, "identification": res.summary(), "calibration": calib,
            "true_payload": {"mass_g": 1e3 * cfg.payload.mass, "length_m": cfg.payload.cable_length}}


def live_metrics(df: pd.DataFrame, truth: pd.DataFrame, rho: float) -> dict:
    """The grading of tests/test_live_estimator.py: the active span after the 1 s start-up."""
    from twin_core.estimation import NisMonitor

    act = df[df.active & df.theta_x.notna()]
    act = act[act.index >= act.index[0] + 1.0]
    out = {"span_s": (float(act.index[0]), float(act.index[-1]))}
    for ax in "xy":
        th = np.interp(act.index, truth.index, truth[f"theta_{ax}"])
        err = act[f"theta_{ax}"].to_numpy() - th
        out[ax] = {"rms_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
                   "max_err_deg": float(np.degrees(np.max(np.abs(err)))),
                   "inside_2sigma": float(np.mean(np.abs(err) < 2 * act[f"sigma_{ax}"].to_numpy())),
                   "peak_true_deg": float(np.degrees(np.max(np.abs(th)))),
                   "median_sigma_deg": float(np.degrees(np.median(act[f"sigma_{ax}"])))}
    nis = act[["nis_x", "nis_y"]].to_numpy()
    out["nis_mean"] = float(np.nanmean(nis))
    # non-overlapping 2 s windows (the test's windows_consistent with step = window = 200 rows)
    mon = NisMonitor(200, rho=rho)
    flags = []
    vals = np.nan_to_num(nis[: len(nis) // 200 * 200], nan=1.0)
    for k, row in enumerate(vals):
        mon.add(list(row))
        if (k + 1) % 200 == 0:
            flags.append(bool(mon.state()["consistent"]))
    out["nis_windows_inside"] = int(sum(flags))
    out["nis_windows"] = len(flags)
    c = act.nis_consistent.dropna()
    out["nis_flag_consistent_share"] = float(np.mean(c.astype(bool))) if len(c) else math.nan
    return out


def move_label(prev_xy, cmd) -> str:
    dx, dy = cmd["x"] - prev_xy[0], cmd["y"] - prev_xy[1]
    if abs(dy) < 1e-9:
        direction = "+x" if dx > 0 else "−x"
    elif abs(dx) < 1e-9:
        direction = "+y" if dy > 0 else "−y"
    else:
        direction = "diagonal"
    return f"{direction} {math.hypot(dx, dy):.2f} m in {cmd['duration_s']:g} s"


def fig_live_twin(workers: int = 2, cache: Path | None = None) -> dict:
    if cache is not None and Path(cache).exists():
        run = pd.read_pickle(cache)
    else:
        run = live_twin_run(workers)
        if cache is not None:
            pd.to_pickle(run, cache)
    df, truth, cmds, p = run["estimates"], run["truth"], run["commands"], run["params"]
    met = live_metrics(df, truth, p.innovation_lag1)
    moves = [(c["t_cf_ms"] / 1000.0, c["t_cf_ms"] / 1000.0 + c["duration_s"], c) for c in cmds
             if c["type"] == "go_to"]
    land = next(c["t_cf_ms"] / 1000.0 for c in cmds if c["type"] == "land")
    t_lo, t_hi = moves[0][0] - 2.0, land + 1.2
    act = df[df.active & df.theta_x.notna()]
    act = act[act.index >= met["span_s"][0]]
    seg = act[(act.index >= t_lo) & (act.index <= t_hi)]
    tz = (truth.index >= t_lo) & (truth.index <= t_hi)

    fig, axes = plt.subplots(3, 1, figsize=(FULL, 4.7), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.0, 0.75], "hspace": 0.13})
    tr = blended_transform_factory(axes[0].transData, axes[0].transAxes)
    prev = (0.0, 0.0)
    for a, b, c in moves:
        for ax in axes:
            ax.axvspan(a, b, color=COLORS["orange"], alpha=0.22, lw=0, zorder=0)
        axes[0].text(0.5 * (a + b), 1.03, move_label(prev, c), transform=tr, ha="center",
                     va="bottom", fontsize=7, color="#444444")
        prev = (c["x"], c["y"])
    axes[0].text(land, 1.03, "land", transform=tr, ha="center", va="bottom", fontsize=7,
                 color="#444444")
    for i, a in enumerate("xy"):
        ax = axes[i]
        th, sd = np.degrees(seg[f"theta_{a}"]), np.degrees(seg[f"sigma_{a}"])
        band(ax, seg.index, th, sd, "live twin estimate (filter)", r"$\pm 2\sigma$", lw=1.0)
        truth_line(ax, truth.index[tz], np.degrees(truth.loc[tz, f"theta_{a}"]))
        ax.axvline(land, color=COLORS["grey"], lw=0.7)
        ax.set_ylabel(rf"$\theta_{a}$ (°)")
        m = met[a]
        ax.text(0.995, 0.03, f"whole flight: RMS {m['rms_deg']:.2f}°\n"
                f"{100 * m['inside_2sigma']:.1f} % inside $\\pm2\\sigma$", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="#333333", linespacing=1.2,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        lim = 1.08 * max(float(np.degrees(np.abs(truth.loc[tz, f"theta_{a}"])).max()),
                         float((th.abs() + 2 * sd).max()))
        ax.set_ylim(-lim, lim)
        panel_label(ax, f"({'ab'[i]})", y=1.0)
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index("live twin estimate (filter)"), lab.index(r"$\pm 2\sigma$"),
             lab.index("hidden truth")]
    fig.subplots_adjust(top=0.90)
    fig.legend([h[k] for k in order], [lab[k] for k in order], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.995), handlelength=2.0, columnspacing=1.8)
    # (c) windowed NIS and its 95 % consistency bounds
    ax = axes[2]
    nseg = df[(df.index >= t_lo) & (df.index <= t_hi) & df.nis_consistent.notna()]
    ax.fill_between(nseg.index, nseg.nis_lo, nseg.nis_hi, color=COLORS["light"], alpha=0.55, lw=0)
    ax.plot(nseg.index, nseg.nis_lo, color=COLORS["limit"], lw=0.9, ls=(0, (1, 1.5)),
            label="95 % consistency bounds")
    ax.plot(nseg.index, nseg.nis_hi, color=COLORS["limit"], lw=0.9, ls=(0, (1, 1.5)))
    ax.axhline(1.0, color=COLORS["grey"], lw=0.6)
    ax.plot(nseg.index, nseg.nis_window_mean, color=COLORS["twin"], lw=1.0,
            label="mean NIS over the last 2 s")
    ax.axvline(land, color=COLORS["grey"], lw=0.7)
    ax.set_ylabel("NIS")
    ax.set_ylim(min(0.45, float(nseg.nis_window_mean.min()) - 0.05),
                max(1.55, float(nseg.nis_window_mean.max()) + 0.1))
    ax.legend(loc="upper left", ncol=2, borderaxespad=0.1)
    ax.text(0.995, 0.04, f"whole flight: mean NIS {met['nis_mean']:.3f};  "
            f"{met['nis_windows_inside']}/{met['nis_windows']} disjoint 2 s windows inside",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#333333")
    ax.set_xlim(t_lo, t_hi)
    ax.set_xlabel("time on the Crazyflie clock (s)")
    panel_label(ax, "(c)", y=1.0)
    fig.align_ylabels(axes)
    save(fig, "fig_live_twin")
    return {"metrics": met, "identification": run["identification"],
            "params": {"length": p.length, "length_std": getattr(p, "length_std", None),
                       "payload_mass_g": getattr(p, "payload_mass_g", None),
                       "innovation_lag1": p.innovation_lag1},
            "segment_s": (t_lo, t_hi), "moves": [(a, b) for a, b, _ in moves], "land_s": land,
            "latency": "not plotted: no live_twin.* recordings with latency samples are stored "
                       "(data/sim/swingsim has none); a replay would time only this script"}


# ====================================================================== A6: thrust margin
THRUST_SIGMA_KG = 0.0003  # 1 sigma of the believed payload mass (trade study MASS_STD)


def thrust_margin_curve(vehicle_mass: float, payload_g: np.ndarray,
                        sigma_kg: float = THRUST_SIGMA_KG) -> np.ndarray:
    return np.array([ThrustMargin(vehicle_mass, 1e-3 * m, sigma_kg).thrust_to_weight
                     for m in payload_g])


def max_payload_g(vehicle_mass: float, sigma_kg: float = THRUST_SIGMA_KG) -> float:
    return 1e3 * ThrustMargin(vehicle_mass, 0.0, sigma_kg).max_payload_mass


def fig_thrust_margin(compare_vehicle_mass: float = 0.044) -> dict:
    m_q = load_config(CONFIG).vehicle.mass
    mp = np.linspace(0.0, 14.0, 281)
    n = thrust_margin_curve(m_q, mp)
    n_alt = thrust_margin_curve(compare_vehicle_mass, mp)
    m_max = max_payload_g(m_q)
    m_max_alt = max_payload_g(compare_vehicle_mass)
    marks = {}
    for m in (4.0, 6.5, 12.0):
        tm = ThrustMargin(m_q, 1e-3 * m, THRUST_SIGMA_KG)
        marks[m] = (tm.thrust_to_weight, tm.ok)

    fig, ax = plt.subplots(figsize=(HALF, 2.35))
    y0 = min(1.25, 0.95 * float(n.min()))
    ax.axhspan(y0, N_MIN, color=COLORS["limit"], alpha=0.06, lw=0)
    ax.axhline(N_MIN, color=COLORS["limit"], lw=1.0, ls=(0, (1, 1.5)))
    ax.text(0.25, y0 + 0.012, rf"NO-GO ($n < n_{{\min}}$)", ha="left", va="bottom",
            fontsize=7, color=COLORS["limit"])
    ax.plot(mp, n_alt, color=COLORS["grey"], lw=0.9, ls=(0, (4, 2)),
            label=rf"$m_q$ = {1e3 * compare_vehicle_mass:g} g (max {m_max_alt:.2f} g)")
    ax.plot(mp, n, color=COLORS["truth"], lw=1.3,
            label=rf"$m_q$ = {1e3 * m_q:g} g, config (max {m_max:.2f} g)")
    ax.plot([m_max, m_max], [y0, N_MIN], color=COLORS["truth"], lw=0.7, ls=(0, (1, 1.5)))
    ax.plot([m_max], [N_MIN], "o", ms=3.0, color=COLORS["truth"], zorder=4)
    ax.text(m_max + 0.2, y0 + 0.01, f"max payload\n{m_max:.2f} g", fontsize=7, ha="left",
            va="bottom", linespacing=1.1)
    for m, (val, ok) in marks.items():
        ax.plot([m], [val], "o" if ok else "X", ms=5.5 if ok else 6.5,
                color=COLORS["green"] if ok else COLORS["limit"], mec="white", mew=0.6, zorder=5)
        ax.annotate(f"{m:g} g", xy=(m, val), xytext=(-4, -4) if ok else (0, 6),
                    textcoords="offset points", ha="right" if ok else "center",
                    va="top" if ok else "bottom", fontsize=7)
    ax.plot([], [], "o", ms=5.5, color=COLORS["green"], mec="white", mew=0.6, label="GO")
    ax.plot([], [], "X", ms=6.5, color=COLORS["limit"], mec="white", mew=0.6, label="NO-GO")
    ax.set_xlim(0, 14)
    ax.set_ylim(y0, float(n_alt.max()) + 0.10)
    ax.set_xlabel(r"believed payload mass $m_p$ (g)")
    ax.set_ylabel(r"thrust-to-weight $n$")
    ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.1, fontsize=6.8)
    save(fig, "fig_thrust_margin")
    return {"vehicle_mass_kg": m_q, "f_max_N": F_MAX_N, "n_min": N_MIN,
            "sigma_g": 1e3 * THRUST_SIGMA_KG, "max_payload_g": m_max,
            "max_payload_g_alt": m_max_alt, "alt_vehicle_mass_kg": compare_vehicle_mass,
            "marks": {m: {"n": v, "go": ok} for m, (v, ok) in marks.items()}}


# ====================================================================== swing-guard policies
GUARD_STUDY = SIM / "guard_policy_study"
GUARD_STYLE = {"none": ("no guard", COLORS["truth"]), "hold": ("hold", COLORS["orange"]),
               "slow": ("slow down", COLORS["twin"])}


def guard_policy_data(study_dir: Path = GUARD_STUDY) -> dict:
    """The stored guard-policy study (experiments/guard_policy_study.py): runs, the traces of the
    first seed, the summary and the paired peak-swing differences against ``none``."""
    runs = pd.read_csv(study_dir / "runs.csv")
    traces = pd.read_csv(study_dir / "traces.csv")
    summary = json.loads((study_dir / "summary.json").read_text())
    base = runs[runs.policy == "none"].set_index(["move_s", "seed"]).peak_swing_deg
    diffs = {}
    for (move_s, policy), g in runs[runs.policy != "none"].groupby(["move_s", "policy"]):
        peak = g.set_index(["move_s", "seed"]).peak_swing_deg
        diffs[(float(move_s), policy)] = (peak - base.loc[peak.index]).to_numpy()
    return {"runs": runs, "traces": traces, "summary": summary, "diffs": diffs}


def _latex_p(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    if p >= 0.001:
        return f"{p:.3f}"
    mant, exp = f"{p:.1e}".split("e")
    return rf"${mant}\cdot10^{{{int(exp)}}}$"


def guard_policy_table(summary: dict, path: Path | None = None) -> Path:
    """tab_guard_policy.tex: the study's medians and paired differences, from summary.json."""
    path = Path(path or (OUT / "tab_guard_policy.tex"))
    lines = [r"% generated by experiments/report_figures_twin.py from "
             r"data/sim/guard_policy_study/summary.json -- do not edit",
             r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Move & Policy & Peak swing & $\Delta$ peak vs.\ no guard [95\,\% CI] & "
             r"Lower/higher & Wilcoxon $p$ & Arrived \\", r"\midrule"]
    for k, m in enumerate(summary["move_times_s"]):
        if k:
            lines.append(r"\addlinespace")
        for policy in ("none", "hold", "slow"):
            r = summary["results"][f"{m:g}s/{policy}"]
            arrived = f"{round(r['arrived_fraction'] * r['n']):d}/{r['n']}"
            name = GUARD_STYLE[policy][0]
            cells = [f"{m:.1f}\\,s" if policy == "none" else "", name,
                     f"{r['peak_swing_deg_median']:.1f}$^\\circ$"]
            if policy == "none":
                cells += ["--", "--", "--"]
            else:
                pr = summary["paired"][f"{m:g}s/{policy}-none"]
                lo, hi = pr["peak_swing_diff_deg_ci95"]
                med = pr["peak_swing_diff_deg_median"]
                fmt = (lambda v: f"{v:+.1f}" if abs(v) >= 0.05 else "0.0")  # math mode: a minus
                cells += [f"${fmt(med)}^\\circ$ [${fmt(lo)}$, ${fmt(hi)}$]",
                          f"{pr['seeds_lower_peak']}/{pr['seeds_higher_peak']}",
                          _latex_p(pr["wilcoxon_p"])]
            cells.append(arrived)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fig_guard_policy() -> dict:
    d = guard_policy_data()
    guard_policy_table(d["summary"])
    s, tr, runs = d["summary"], d["traces"], d["runs"]
    limit = s["limit_deg"]
    move0 = min(s["move_times_s"])
    seed0 = int(tr.seed.min())
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.25),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.05], "wspace": 0.5})
    ax_sw, ax_x, ax_d = axes
    t_act = None
    for policy in ("none", "hold", "slow"):
        g = tr[(tr.policy == policy) & (tr.move_s == move0)]
        label, color = GUARD_STYLE[policy]
        ax_sw.plot(g.t, g.swing_deg, color=color, lw=1.0, label=label)
        ax_x.plot(g.t, g.x, color=color, lw=1.0, label=label)
        r = runs[(runs.policy == policy) & (runs.move_s == move0) & (runs.seed == seed0)]
        if policy != "none" and np.isfinite(r.first_action_s.iloc[0]):
            t_act = float(r.first_action_s.iloc[0])
    ax_sw.axhline(limit, color=COLORS["limit"], lw=0.9, ls=(0, (1, 1.5)))
    ax_sw.text(5.9, limit + 0.8, f"limit {limit:g}°", color=COLORS["limit"], fontsize=7,
               ha="right", va="bottom")
    for ax in (ax_sw, ax_x):
        ax.axvspan(0.0, move0, color=COLORS["light"], alpha=0.45, lw=0)
        if t_act is not None:
            ax.axvline(t_act, color=COLORS["grey"], lw=0.7, ls=(0, (3, 2)))
        ax.set_xlim(0, 6)
        ax.set_xlabel("time since the move (s)")
    ax_sw.set_ylim(0, None)
    if t_act is not None:
        ax_sw.text(t_act - 0.1, 0.62 * ax_sw.get_ylim()[1], "guard acts", fontsize=6.8,
                   color=COLORS["grey"], ha="right", va="center", rotation=90)
    ax_sw.set_ylabel("true swing angle (°)")
    ax_sw.legend(loc="upper right", handlelength=1.4, borderaxespad=0.1, fontsize=6.8)
    target = s["target"][0]
    ax_x.axhspan(target - 0.10, target + 0.10, color=COLORS["green"], alpha=0.10, lw=0)
    ax_x.axhline(target, color=COLORS["green"], lw=0.7)
    ax_x.text(5.9, target - 0.12, "target ± 0.10 m", fontsize=6.8, color=COLORS["green"],
              ha="right", va="top")
    ax_x.set_ylabel("drone position x (m)")
    ax_x.set_ylim(-0.05, 1.2)

    cats = [(m, p) for m in s["move_times_s"] for p in ("hold", "slow")]
    rng = np.random.default_rng(0)
    for i, (m, p) in enumerate(cats):
        v = d["diffs"][(float(m), p)]
        _, color = GUARD_STYLE[p]
        ax_d.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=7, color=color, alpha=0.75,
                     lw=0, zorder=3)
        med = float(np.median(v))
        ax_d.plot([i - 0.28, i + 0.28], [med, med], color=COLORS["truth"], lw=1.4, zorder=4)
        ax_d.text(i, max(v) + 1.2, f"{med:+.1f}°" if abs(med) >= 0.05 else "0.0°",
                  ha="center", va="bottom", fontsize=6.8)
    ax_d.axhline(0.0, color=COLORS["grey"], lw=0.8)
    ax_d.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, color=GUARD_STYLE[p][1],
                                label=GUARD_STYLE[p][0]) for p in ("hold", "slow")]
                + [Line2D([], [], color=COLORS["truth"], lw=1.4, label="median")],
                loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=6.8,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0)
    ax_d.set_xticks(range(len(cats)))
    ax_d.set_xticklabels([f"{'hold' if p == 'hold' else 'slow'}\n{m:g} s" for m, p in cats],
                         fontsize=7)
    ax_d.set_xlim(-0.6, len(cats) - 0.4)
    ax_d.set_ylim(min(-5.0, min(float(np.min(v)) for v in d["diffs"].values()) - 1.0),
                  max(float(np.max(v)) for v in d["diffs"].values()) + 5.0)
    ax_d.set_ylabel("peak swing − no guard (°)")
    ax_d.grid(axis="x", visible=False)
    for ax, lab in zip(axes, "abc"):
        panel_label(ax, f"({lab})")
    save(fig, "fig_guard_policy")
    return {"seed": seed0, "move_s": move0, "first_action_s": t_act,
            "paired": s["paired"], "results": s["results"]}


# ====================================================================== main
FIGURES = {
    "fig_flight_overview": fig_flight_overview,
    "fig_frequency_ratio": fig_frequency_ratio,
    "fig_identification_example": fig_identification_example,
    "fig_identification_mc": fig_identification_mc,
    "fig_live_twin": fig_live_twin,
    "fig_thrust_margin": fig_thrust_margin,
    "fig_guard_policy": fig_guard_policy,
}


def _jsonable(o):
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), metavar="NAME",
                    help=f"build only these figures ({', '.join(FIGURES)})")
    ap.add_argument("--workers", type=int, default=2,
                    help="processes for the live-twin flights (at most 2)")
    ap.add_argument("--live-cache", type=Path, default=None, metavar="FILE",
                    help="pickle of the simulated live-twin run: reused if it exists, written "
                         "otherwise (for re-styling without re-simulating; never under data/)")
    args = ap.parse_args()
    apply()
    for name in args.only or FIGURES:
        fn = FIGURES[name]
        out = fn(args.workers, args.live_cache) if name == "fig_live_twin" else fn()
        print(f"== {name}")
        print(json.dumps({k: v for k, v in out.items()}, indent=1, default=_jsonable)[:6000])


if __name__ == "__main__":
    main()
