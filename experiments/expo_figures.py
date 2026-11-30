"""Figures for the expo poster from the 2026-11-30 lab session (closed loop on the real drone).

Output: ``Project/expo/figures/<name>.pdf`` (vector, for the poster) and ``.png`` (preview).

  fig_loop          the twin's closed loop on the real drone (schematic)
  fig_lps           the laboratory: Loco anchors, take-off box, trips, camera (top and side view)
  fig_forecast      the twin's pre-flight forecast of the peak swing against the real flight
  fig_routes        the twin's route against the baselines: trip time and swing at B
  fig_camera        the live twin against the camera (trip 1 time series + all flights)
  fig_stability     string length: stable at 20.5 cm, oscillating at 26.5, 30, 42 cm
  fig_dashboard     the live dashboard of demo 1 at the moment the guard acts

    .venv/Scripts/python experiments/expo_figures.py [names...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "flight_scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from report_figures_hardware import apply_latex as _apply_latex  # noqa: E402

FS = 1.4  # poster: every text 1.4x the report size (figures print at ~1:1 in a column)
PREFIX = ""  # --report: report scale (FS 1.0) into Project/report/figures as fig_cl_<name>


def apply_latex():
    _apply_latex()
    for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
              "ytick.labelsize", "legend.fontsize"):
        plt.rcParams[k] = plt.rcParams[k] * FS

SESSION = REPO / "data" / "raw" / "session_2026-11-30"
CAMERA = REPO / "docs" / "lab_loop" / "camera"
OUT = REPO.parent / "expo" / "figures"
GREEN, TEAL, ORANGE, INK, GREY, LIGHT = "#006633", "#008f94", "#eb6834", "#1a1a1a", "#8a8986", "#d9d8d4"
RED = "#c0392b"


def stem(name: str) -> str:
    return PREFIX + name[len("fig_"):] if PREFIX else name


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    name = stem(name)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


def style(ax):
    ax.grid(True, color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ====================================================================== schematics
def box(ax, x, y, w, h, title, lines, color, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fill, ec=color, lw=1.4))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=10.5 * FS,
            color=color, fontweight="bold")
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.085 - 0.045 * k, s, ha="center", va="top", fontsize=8.3 * FS,
                color=INK)


def arrow(ax, p, q, color, text=None, rad=0.0, tx=0.0, ty=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha="center", va="center",
                fontsize=8 * FS, color=color, bbox=dict(fc="white", ec="none", pad=1.2))


def fig_loop():
    """The loop as a cycle: asset -> live twin -> dashboard (top); identify -> decide -> act
    (bottom, right to left); act -> asset is the return arrow (straight up), live twin -> act the
    in-flight guard."""
    apply_latex()
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 0.60); ax.axis("off")
    W, H = 0.27, 0.225
    X = (0.005, 0.365, 0.725)
    YT, YB = 0.37, 0.03
    def b(x, y, title, lines, c, fill):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.008,rounding_size=0.018",
                                    fc=fill, ec=c, lw=1.3))
        ax.text(x + W / 2, y + H - 0.03, title, ha="center", va="top", fontsize=10 * FS, color=c,
                fontweight="bold")
        for k, t in enumerate(lines):
            ax.text(x + W / 2, y + H - 0.078 - 0.04 * k, t, ha="center", va="top", fontsize=7.8 * FS,
                    color=INK)
    b(X[0], YT, "Physical asset", ["Crazyflie 2.1 Brushless", "bead on a string (no sensor)",
      "UWB positioning, 8 anchors"], GREEN, "#f1f7f3")
    b(X[1], YT, "Live twin", ["Kalman filter on telemetry", "hidden swing $\pm 2\sigma$",
      "consistency, latency"], TEAL, "#eef7f7")
    b(X[2], YT, "Dashboard", ["measured vs predicted", "and the error between them",
      "decision, health, guard"], INK, "#f6f6f6")
    b(X[2], YB, "Identify", ["calibration hover", "identification flight",
      "mass, length, damping, wake"], TEAL, "#eef7f7")
    b(X[1], YB, "Decide", ["forecast every route", "closed-loop model, surrogate",
      "GO/NO-GO, fastest safe route"], ORANGE, "#fdf3ee")
    b(X[0], YB, "Act", ["upload the route", "into the drone's memory",
      "guard: slow down in flight"], ORANGE, "#fdf3ee")
    mid_t, mid_b = YT + H / 2, YB + H / 2
    arrow(ax, (X[0] + W, mid_t), (X[1], mid_t), TEAL)
    ax.text((X[0] + W + X[1]) / 2, mid_t + 0.018, "radio\n100 Hz", ha="center", va="bottom",
            fontsize=7.5 * FS, color=TEAL, linespacing=1.1)
    arrow(ax, (X[1] + W, mid_t), (X[2], mid_t), TEAL)
    arrow(ax, (X[2] + W / 2, YT), (X[2] + W / 2, YB + H), TEAL)
    ax.text(X[2] + W / 2 + 0.012, (YT + YB + H) / 2, "flight logs", ha="left", va="center", fontsize=7.5 * FS, color=TEAL)
    arrow(ax, (X[2], mid_b), (X[1] + W, mid_b), TEAL)
    ax.text((X[1] + W + X[2]) / 2, mid_b + 0.022, "belief", ha="center", fontsize=7.5 * FS, color=TEAL)
    arrow(ax, (X[1], mid_b), (X[0] + W, mid_b), ORANGE)
    ax.text((X[0] + W + X[1]) / 2, mid_b + 0.022, "route", ha="center", fontsize=7.5 * FS, color=ORANGE)
    arrow(ax, (X[0] + W / 2, YB + H), (X[0] + W / 2, YT), ORANGE, lw=2.2)
    ax.text(X[0] + W / 2 + 0.012, (YT + YB + H) / 2, "commands", ha="left", va="center",
            fontsize=8 * FS, color=ORANGE, fontweight="bold")
    arrow(ax, (X[1] + 0.02, YT), (X[0] + W - 0.02, YB + H), ORANGE, rad=0.0)
    ax.text((X[1] + X[0] + W) / 2 + 0.03, (YT + YB + H) / 2 + 0.005, "guard", ha="left", va="center", fontsize=7.5 * FS, color=ORANGE)
    save(fig, "fig_loop")


def fig_lps():
    apply_latex()
    anchors = [(2.498, 3.122, 2.55), (2.498, 3.122, 0.60), (2.498, -3.061, 0.60),
               (2.498, -3.061, 2.55), (-2.498, -3.061, 2.55), (-2.498, -3.061, 0.60),
               (-2.500, 3.120, 0.60), (-2.498, 3.122, 2.55)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    # top view
    a.add_patch(Rectangle((-2.5, -3.06), 5.0, 6.18, fc="#f6f7f6", ec=GREY, lw=0.8, ls="-"))
    for x, y, z in anchors:  # two anchors per corner (0.60 m and 2.55 m): drawn side by side
        a.plot(x + (0.13 if z > 1 else -0.13) * (1 if x > 0 else -1), y, marker="^", ms=8,
               color=GREEN if z > 1 else TEAL, mec="white", mew=0.6)
    a.add_patch(Rectangle((-0.25, -0.25), 0.5, 0.5, fc="#ffffff", ec=INK, lw=1.0))
    a.annotate("", (0.75, 0), (0.0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5))
    a.annotate("", (-1.0, 0), (0.0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5,
                                                        ls="--"))
    a.plot([0.75, -1.0], [0, 0], "o", color=ORANGE, ms=4)
    a.text(0.85, 0.30, "B (0.75 m)", fontsize=7.5 * FS, color=ORANGE)
    a.text(-1.1, 0.30, "B$'$ (1.0 m)", fontsize=7.5 * FS, color=ORANGE, ha="right")
    a.text(0, -0.75, "take-off box", fontsize=7.5 * FS, ha="center")
    a.plot(0.1, -2.6, marker="s", ms=6, color=INK)
    a.annotate("camera", (0.1, -2.6), (0.6, -2.3), fontsize=7.5 * FS, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    a.annotate("", (0.1, -0.6), (0.1, -2.45), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, ls=":"))
    a.set_xlim(-3.0, 3.0); a.set_ylim(-3.5, 3.6); a.set_aspect("equal")
    a.set_xlabel("$x$ (m)"); a.set_ylabel("$y$ (m)"); a.set_title("(a) Top view: 8 UWB anchors", fontsize=9 * FS)
    style(a)
    a.plot([], [], "^", color=GREEN, label="anchor at 2.55 m"); a.plot([], [], "^", color=TEAL, label="anchor at 0.60 m")
    a.legend(loc="upper center", ncol=2, fontsize=7 * FS, bbox_to_anchor=(0.5, -0.17))
    # side view (x-z)
    for z, c in ((2.55, GREEN), (0.60, TEAL)):
        for x in (-2.5, 2.5):
            b.plot(x, z, marker="^", ms=8, color=c, mec="white", mew=0.6)
    b.add_patch(Rectangle((-0.25, 0), 0.5, 0.9, fc="#ffffff", ec=INK, lw=1.0))
    b.text(0.33, 0.45, "box\n0.9 m", ha="left", va="center", fontsize=7 * FS)
    for x0 in (0.0, 0.75):
        b.plot([x0 - 0.07, x0 + 0.07], [1.5, 1.5], color=INK, lw=3)
        b.plot([x0, x0 + (0.05 if x0 else 0)], [1.5, 1.31], color=GREY, lw=0.8)
        b.plot(x0 + (0.05 if x0 else 0), 1.31, "o", color=ORANGE, ms=4)
    b.annotate("", (0.75, 1.62), (0.0, 1.62), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4))
    b.text(0.37, 1.70, "out, hold at B, back", ha="center", fontsize=7.5 * FS, color=ORANGE)
    b.axhline(1.5, color=GREY, lw=0.5, ls=":"); b.text(-2.3, 1.53, "hover 1.5 m", fontsize=7 * FS, color=GREY)
    b.text(0.95, 1.18, "string\n0.19-0.21 m", fontsize=7 * FS, color=GREY)
    b.set_xlim(-2.9, 2.9); b.set_ylim(0, 2.9)
    b.set_xlabel("$x$ (m)"); b.set_ylabel("$z$ (m)"); b.set_title("(b) Side view: heights and the trip", fontsize=9 * FS)
    style(b)
    fig.tight_layout()
    save(fig, "fig_lps")


# ====================================================================== results
def trips() -> pd.DataFrame:
    from lab_compare import summarize
    rows = [x for f in sorted(SESSION.glob("route_*")) if (x := summarize(f))]
    return pd.DataFrame(rows)


ROLE = {"zvd 1.25 s": ("twin: ZVD 1.25 s", TEAL, "o"), "none 1.75 s": ("plain fast 1.75 s", ORANGE, "s"),
        "none 4 s": ("plain slow 4 s", GREY, "D")}


def fig_forecast():
    apply_latex()
    d = trips()
    d = d[d.route.isin(ROLE)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for i, r in d.iterrows():
        lab, c, m = ROLE[r.route]
        ax.plot([i, i], [r.forecast_peak_p50, r.forecast_peak_p95], color=c, lw=6, alpha=0.35,
                solid_capstyle="butt")
        ax.plot(i, r.forecast_peak_p50, "_", color=c, ms=16, mew=2)
        ax.plot(i, r.peak_deg, marker=m, color=INK, ms=7, mfc=c, mec=INK)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([f"{r.time}\n{ROLE[r.route][0].split(':')[0].replace('plain ', '')}" for _, r in d.iterrows()], fontsize=7 * FS)
    ax.set_ylabel("peak swing (deg)")
    ax.set_title("Pre-flight forecast (bar: median to 95th percentile) and the real peak (marker), 9 g bead", fontsize=9 * FS)
    ax.plot([], [], color=GREY, lw=6, alpha=0.35, label="forecast median to p95")
    ax.plot([], [], "o", color=INK, mfc="white", label="real peak (live twin)")
    ax.legend(loc="lower right", fontsize=7.5 * FS)
    inside = int((d.peak_deg <= d.forecast_peak_p95).sum())
    ax.text(0.01, 0.95, f"{inside} of {len(d)} real peaks at or below the forecast 95th percentile",
            transform=ax.transAxes, fontsize=8 * FS, va="top")
    ax.set_ylim(10, 35)
    style(ax)
    save(fig, "fig_forecast")


def fig_routes():
    apply_latex()
    d = trips()
    d = d[d.route.isin(ROLE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for route, (lab, c, m) in ROLE.items():
        s = d[d.route == route]
        a.plot(s.trip_s, s.at_B_rms_deg, m, color=c, ms=7, alpha=0.55, mec="none")
        a.errorbar(s.trip_s.mean(), s.at_B_rms_deg.mean(), yerr=s.at_B_rms_deg.std() if len(s) > 1 else 0,
                   fmt=m, color=c, ms=9, mec=INK, capsize=3, label=f"{lab} (n={len(s)})")
        b.plot(s.trip_s, s.peak_deg, m, color=c, ms=7, alpha=0.55, mec="none")
        b.errorbar(s.trip_s.mean(), s.peak_deg.mean(), yerr=s.peak_deg.std() if len(s) > 1 else 0,
                   fmt=m, color=c, ms=9, mec=INK, capsize=3)
    a.set_xlabel("trip time (s)"); a.set_ylabel("swing at B, RMS (deg)")
    a.set_title("(a) Calm at B (where a load is released)", fontsize=9 * FS)
    b.set_xlabel("trip time (s)"); b.set_ylabel("peak swing (deg)")
    b.set_title("(b) Peak swing over the trip", fontsize=9 * FS)
    fig.legend(*a.get_legend_handles_labels(), fontsize=7 * FS, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    for ax in (a, b):
        style(ax)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_routes")


def fig_camera():
    apply_latex()
    import video_track_session as v
    cam = pd.read_csv(CAMERA / "track_20261130_173143.csv").dropna(subset=["angle_deg"])
    res = json.loads((CAMERA / "compare_20261130_173143.json").read_text())
    meta = json.loads((SESSION / "route_173142" / "meta.json").read_text())
    live = pd.read_csv(SESSION / "route_173142" / "live_twin.csv", index_col=0)
    lv = live[live.status == "tracking"].dropna(subset=["theta_x_deg"])
    t_cf0 = v.cf_from_host(meta)(v.video_start_host_s("20261130_173143.mp4"))
    t = lv.index.to_numpy() - t_cf0 + res["clock_offset_s"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [2.1, 1]})
    g = res["gain"]
    a.fill_between(t, g * (lv.theta_x_deg - 2 * lv.sigma_deg), g * (lv.theta_x_deg + 2 * lv.sigma_deg),
                   color=TEAL, alpha=0.18, lw=0)
    a.plot(t, g * lv.theta_x_deg, color=TEAL, lw=1.1, label="live twin (radio, real time)")
    a.plot(cam.t_video_s, cam.angle_deg - np.median(cam.angle_deg), ".", color=INK, ms=2.2,
           label="camera (referee)")
    tl = json.loads((SESSION / "route_173142" / "live_twin.json").read_text())["timeline"]
    t_trip = tl["t0"] - t_cf0 + res["clock_offset_s"]
    a.axvspan(t_trip, t_trip + tl["end"], color=ORANGE, alpha=0.08, lw=0)
    a.text(t_trip + tl["end"] / 2, 17, "trip", ha="center", fontsize=7.5 * FS, color=ORANGE)
    a.set_xlim(cam.t_video_s.min(), cam.t_video_s.max()); a.set_ylim(-22, 22)
    a.set_xlabel("video time (s)"); a.set_ylabel("swing angle (deg)")
    a.set_title(f"(a) Twin trip 1: $r$ = {res['r']:.2f}, RMS difference {res['rmse_deg']:.1f}$^\\circ$", fontsize=9 * FS)
    a.legend(fontsize=7 * FS, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.10), frameon=False)
    d = pd.read_csv(CAMERA / "camera_vs_twin.csv")
    s = json.loads((CAMERA / "summary.json").read_text())
    d.loc[d.flight == "hover_192435", "r"] = s["hover"]["r"]
    names = {"route_173142": "twin 1", "route_173936": "fast 1", "route_174226": "slow 1",
             "route_174558": "twin 2", "route_174721": "fast 2", "route_175348": "slow 2",
             "route_175522": "twin 3", "hover_192435": "hover", "route_193335": "demo 1",
             "route_194326": "demo 2"}
    y = np.arange(len(d))
    b.barh(y, d.r, color=[TEAL if "twin" in names[f] else (GREEN if "demo" in names[f] or "hover" in names[f] else GREY) for f in d.flight], height=0.65)
    b.set_yticks(y); b.set_yticklabels([names[f] for f in d.flight], fontsize=7 * FS); b.invert_yaxis()
    b.set_xlim(0.5, 1.0); b.set_xlabel("correlation $r$")
    b.axvline(s["r_median"], color=INK, lw=0.8, ls="--")
    b.text(s["r_median"] - 0.01, 0.015, f"median {s['r_median']:.2f}", fontsize=7 * FS, va="bottom",
           ha="right", transform=b.get_xaxis_transform(),
           bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    b.set_title("(b) All 10 filmed flights", fontsize=9 * FS)
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    save(fig, "fig_camera")


def tilt_series(folder: str):
    m = json.loads((SESSION / folder / "meta.json").read_text())
    a = pd.read_parquet(SESSION / folder / "att.parquet")
    t_to = next(c["t_cf_ms"] for c in m["commands"] if c["type"] == "takeoff") / 1000
    t = a.t_cf_ms.to_numpy() / 1000 - t_to
    qx, qy = a["stateEstimate.qx"].to_numpy(), a["stateEstimate.qy"].to_numpy()
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1)))
    end = next((c["t_cf_ms"] / 1000 - t_to for c in m["commands"] if c["type"] in ("tilt_land", "safety_stop")), None)
    return t, tilt, end


def fig_stability():
    apply_latex()
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    cases = [("hover_192435", "4 g on 20.5 cm: stable", GREEN), ("identify_191531", "4 g on 26.5 cm", ORANGE),
             ("identify_185124", "new payload on 30 cm", RED), ("identify_184126", "new payload on 42 cm", INK)]
    for f, lab, c in cases:
        t, tilt, end = tilt_series(f)
        sel = (t >= 0) & (t <= (end if end is not None else 14))
        ax.plot(t[sel], tilt[sel], color=c, lw=1.1, label=lab + ("" if end is None else
                (": tilt watch, landed" if f != "identify_184126" else ": motors cut")))
    ax.axhline(18, color=RED, lw=0.9, ls="--"); ax.text(13.8, 18.6, "tilt watch 18$^\\circ$", ha="right", fontsize=7.5 * FS, color=RED)
    ax.set_xlim(0, 14); ax.set_ylim(0, 30)
    ax.set_xlabel("time after take-off (s)"); ax.set_ylabel("drone tilt (deg)")
    ax.set_title("Same drone, same day: the swing on long strings grows into an oscillation", fontsize=9 * FS)
    ax.legend(fontsize=7 * FS, loc="upper left", ncol=2)
    style(ax)
    save(fig, "fig_stability")


def fig_dashboard():
    """Demo 1 rebuilt from its live-twin record, frozen 1.5 s after the guard acted."""
    from live_dashboard import render_png  # noqa: F401  (style)
    import live_dashboard as dash
    import matplotlib.pyplot as plt2
    plan = json.loads((SESSION / "plan_demo_4g_loiter.json").read_text())
    F = SESSION / "route_193335"
    fr = pd.read_csv(F / "live_twin.csv", index_col=0)
    tw = json.loads((F / "live_twin.json").read_text())
    tl, guard = tw["timeline"], tw["guard"]
    from fly_route import decision_card, subtitle
    d = plan["decision"]
    msgs = [{"type": "setup", "limit_deg": plan["live"]["guard_limit_deg"], "axis_u": [1.0, 0.0],
             "limit_label": "Guard ceiling", "band": plan["live"]["band"],
             "timeline": {"out_end": tl["out_end"], "back_start": tl["back_start"], "end": tl["end"]},
             "subtitle": subtitle(d), "decision": decision_card(d, d.get("best_admissible") or {}, plan["live"], "added")},
            {"type": "trip_start", "t0": tl["t0"]}]
    t_cut = guard["fired"]["t"] + 1.5
    for t, r in fr[fr.index <= t_cut].iterrows():
        msgs.append({"type": "sample", "t": float(t), **{k: (None if pd.isna(v) else v) for k, v in r.items()},
                     "nis_consistent": True, "latency_p95_ms": 7.2, "ambient_deg": guard["ambient_deg"]})
        if abs(t - guard["fired"]["t"]) < 0.006:
            msgs.append({"type": "guard", **guard["fired"]})
    if not any(m["type"] == "guard" for m in msgs):
        msgs.append({"type": "guard", **guard["fired"]})
    fig = plt2.figure(figsize=(15, 8.6))
    view = dash.DashboardView(fig, window_s=26.0)
    for m in msgs:
        view.apply(m)
    view.draw()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem('fig_dashboard')}.png", dpi=170, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(OUT / f"{stem('fig_dashboard')}.pdf", bbox_inches="tight", pad_inches=0.3)
    plt2.close(fig)
    print("saved", OUT / "fig_dashboard.pdf")


ALL = {"fig_loop": fig_loop, "fig_lps": fig_lps, "fig_forecast": fig_forecast, "fig_routes": fig_routes,
       "fig_camera": fig_camera, "fig_stability": fig_stability, "fig_dashboard": fig_dashboard}



def _frame(video: str, t: float) -> np.ndarray:
    import subprocess
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i",
                          str(REPO.parent / "Media" / "session_2026-11-30" / "originals" / video),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(1080, 1920, 3)


def fig_setup():
    apply_latex()
    from PIL import Image
    tripod = np.asarray(Image.open(REPO.parent / "Media" / "photo_2026-11-30_01-03-53.jpg").convert("RGB"))
    flight = _frame("20261130_173143.mp4", 20.0)
    close = _frame("20261130_173143.mp4", 44.8)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [0.62, 1.45, 1.0]})
    a, b, c = axs
    a.imshow(tripod[250:2300, 150:1150]); a.set_title("(a) UWB anchor on its tripod", fontsize=8.5 * FS)
    lab_box = dict(fc="white", ec="none", alpha=0.88, pad=1.5)
    a.annotate("UWB anchor\n(2.55 m)", (533, 349), (560, 760), fontsize=7 * FS, color=ORANGE, bbox=lab_box,
               ha="center", arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
    fl = flight[250:850, 650:1550]
    b.imshow(fl); b.set_title("(b) Drone C1 in flight with the 9 g bead", fontsize=8.5 * FS)
    b.annotate("Crazyflie 2.1 Brushless\n(guards, UWB deck)", (262, 232), (470, 110), fontsize=7.5 * FS,
               color=GREEN, bbox=lab_box, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1))
    b.annotate("bead on a 0.19 m string\n(no sensor: the swing is hidden)", (240, 380), (440, 500),
               fontsize=7.5 * FS, color=ORANGE, bbox=lab_box,
               arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
    c.imshow(close[100:1000, 450:1700]); c.set_title("(c) On the take-off box (0.9 m)", fontsize=8.5 * FS)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#cccccc")
    fig.tight_layout()
    save(fig, "fig_setup")


ALL["fig_setup"] = fig_setup


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        args.remove("--report")
        FS, OUT, PREFIX = 1.0, REPO.parent / "report" / "figures", "fig_cl_"
    for name in (args or ALL):
        ALL[name]()
