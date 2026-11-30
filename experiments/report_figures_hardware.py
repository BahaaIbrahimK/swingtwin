"""Final-report figures of the laboratory experiments (lab session 2, 2026-11-29, drone C1).

Every number comes from docs/real_flights/ (written by experiments/real_flights.py and
experiments/video_swing.py) or from the stored flights; the photographs and video frames come
from Project/Media and docs/real_flights/frames. Figures go to <Project>/report/figures as PDF +
PNG. Text is set in Computer Modern (the report's Latin Modern body font) with mathtext.

    fig_hw_setup           laboratory, drone and bead, scale readings, radio link (annotated)
    fig_hw_sequence        four synchronised video frames of identification flight identify_164616
    fig_hw_camera          camera-measured swing angle against the twin's reconstruction
    fig_hw_identification  payload mass and effective length against scale and ruler
    fig_hw_model_update    hover rotor speed, swing excitation and ambient swing: real, v1, v2
    fig_hw_spectra         spectra of the measured body specific force: real, v1, v2
    fig_hw_forecast        held-out forecasts of the eight real moves, v1 and v2

    .venv/Scripts/python experiments/report_figures_hardware.py
    .venv/Scripts/python experiments/report_figures_hardware.py --only fig_hw_camera
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_style import COLORS, FULL, apply, panel_label, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "real_flights"
FRAMES = RESULTS / "frames"
MEDIA = REPO.parent / "Media"
SESSION = REPO / "data" / "raw" / "session_2026-11-29"
VIDEO_FLIGHT = "identify_164616"
VIDEO = MEDIA / "video_2026-11-30_01-03-32.mp4"

GREEN, TEAL, ORANGE = COLORS["green"], COLORS["teal"], COLORS["orange"]
REAL, V1, V2 = COLORS["truth"], COLORS["grey"], TEAL
LABEL = {"identify_163742": r"4 g, flight 1", "identify_164616": r"4 g, flight 2",
         "identify_170358": r"9 g, flight 1", "identify_172024": r"9 g, flight 2"}


def apply_latex() -> None:
    """Report style with Computer Modern text and maths (matches the LaTeX body font)."""
    apply()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
    })


def results() -> dict:
    return json.loads((RESULTS / "results_real.json").read_text())


def video_info() -> dict:
    info = json.loads((RESULTS / "video_track_bead_black.json").read_text())
    return next(c for c in info["comparisons"] if c["flight"] == info["best"])


def t0_of(flight: str) -> float:
    return float(json.loads((SESSION / flight / "meta.json").read_text())["protocol_t0_cf_s"])


def label_box(ax, xy, text, xytext, color, ha="left", fontsize=7.2):
    ax.annotate(text, xy=xy, xytext=xytext, textcoords="data", fontsize=fontsize, ha=ha,
                va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.8, alpha=0.93),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=2,
                                mutation_scale=7))


def show(ax, img, letter):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#bdbcb8")
        s.set_linewidth(0.6)
    panel_label(ax, letter, x=0.0, y=1.015)
    ax.texts[-1].set_ha("left")


# ------------------------------------------------------------------ setup
def fig_hw_setup():
    lab = Image.open(FRAMES / "lab_overview_v5.png").crop((170, 40, 750, 640))
    box = Image.open(FRAMES / "box_blackbead_portrait_v20.png").crop((0, 250, 720, 1000))
    drone = Image.open(MEDIA / "photo_2026-11-30_01-03-39.jpg").crop((0, 560, 1183, 1743))
    bead = Image.open(MEDIA / "photo_2026-11-30_01-03-44.jpg").crop((0, 720, 1183, 1903))
    radio = Image.open(MEDIA / "photo_2026-11-30_01-03-51.jpg").crop((900, 290, 1793, 1183))

    fig = plt.figure(figsize=(FULL, 5.75))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.12, 0.74], hspace=0.16, wspace=0.12)
    a = fig.add_subplot(gs[0, :3])
    b = fig.add_subplot(gs[0, 3:])
    c = fig.add_subplot(gs[1, :2])
    d = fig.add_subplot(gs[1, 2:4])
    e = fig.add_subplot(gs[1, 4:])
    show(a, lab, "(a)")
    label_box(a, (250, 54), "Loco UWB anchor on tripod\n(1 of 8; $z$ = 0.60 or 2.55 m)", (420, 135),
              GREEN, ha="center")
    label_box(a, (420, 365), "take-off and landing box\n(top at 0.9 m)", (395, 470), TEAL, ha="center")
    label_box(a, (395, 352), "drone + bead", (520, 300), ORANGE, ha="center")
    show(b, box, "(b)")
    label_box(b, (500, 500), "Crazyflie 2.1 Brushless (C1)\nLoco UWB deck underneath", (430, 690),
              GREEN, ha="center")
    label_box(b, (172, 197), "bead (4.0 g)", (180, 80), ORANGE, ha="center")
    label_box(b, (385, 212), "string, hangs 0.18 m", (560, 120), TEAL, ha="center")
    show(c, drone, "(c)")
    c.set_xlabel("vehicle with battery and deck: 42 g", fontsize=7.4, labelpad=3)
    show(d, bead, "(d)")
    d.set_xlabel("4 g bead with its string", fontsize=7.4, labelpad=3)
    show(e, radio, "(e)")
    e.set_xlabel("Crazyradio 2.0: radio link to the twin", fontsize=7.4, labelpad=3)
    return save(fig, "fig_hw_setup")


# ------------------------------------------------------------------ video sequence
def fig_hw_sequence():
    import subprocess

    track = pd.read_csv(RESULTS / "video_track_bead_black.csv")
    vi = video_info()
    off = vi["offset_s"]
    t0 = t0_of(VIDEO_FLIGHT)
    rec = pd.read_csv(RESULTS / f"reconstruction_{VIDEO_FLIGHT}.csv", index_col=0)
    tp_rec = rec.index.to_numpy() - t0
    shots = [(24.917, "hover (mass window)"), (27.85, "nudge out, accelerating"),
             (28.45, "end of the nudge"), (32.117, "free swing")]
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.95), gridspec_kw={"wspace": 0.05})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.11)
    for k, (ax, (tv, what)) in enumerate(zip(axes, shots)):
        r = track.iloc[(track.t_video_s - tv).abs().argmin()]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{r.t_video_s:.4f}", "-i", str(VIDEO),
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        img = np.frombuffer(raw, np.uint8).reshape(720, 1280, 3)
        cx, cy = r.drone_x, r.drone_y
        x0, y0, w, h = int(cx - 150), int(cy - 75), 300, 400
        ax.imshow(img[y0:y0 + h, x0:x0 + w], extent=(x0, x0 + w, y0 + h, y0))
        ax.set_xlim(x0, x0 + w)
        ax.set_ylim(y0 + h, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_color("#bdbcb8")
            s.set_linewidth(0.6)
        L = np.hypot(r.bead_x - cx, r.bead_y - cy)
        ax.plot([cx, cx], [cy, cy + L * 1.05], ls=(0, (3, 2)), color=GREEN, lw=0.9)  # vertical
        ax.plot([cx, r.bead_x], [cy, r.bead_y], color=ORANGE, lw=1.4)  # cable direction
        ax.plot(cx, cy, "o", ms=4.5, mfc="white", mec=GREEN, mew=1.2)
        ax.plot(r.bead_x, r.bead_y, "o", ms=9, mfc="none", mec=TEAL, mew=1.2)
        th = np.radians(r.angle_deg)
        if abs(r.angle_deg) > 2:
            phi = np.linspace(0, th, 30)
            R = 0.55 * L
            ax.plot(cx + R * np.sin(phi), cy + R * np.cos(phi), color=ORANGE, lw=1.0)
            ax.text(cx + 0.62 * L * np.sin(th / 2) + (6 if th > 0 else -6), cy + 0.66 * L * np.cos(th / 2),
                    r"$\theta$", color=ORANGE, fontsize=9, ha="left" if th > 0 else "right")
        tp = r.t_video_s - off
        twin = float(np.interp(tp, tp_rec, np.degrees(rec["theta_x"].to_numpy())))
        ax.text(0.03, 0.035, f"camera  ${r.angle_deg:+.1f}^\\circ$\ntwin $\\hat\\theta_x$  ${twin:+.1f}^\\circ$",
                transform=ax.transAxes, fontsize=6.8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bdbcb8", lw=0.6, alpha=0.92))
        ax.set_title(f"({'abcd'[k]}) $t$ = {tp:.2f} s\n{what}", fontsize=7.3, pad=3, linespacing=1.15)
        if k in (1, 2):
            ax.annotate("", xy=(cx + 135, y0 + 30), xytext=(cx + 75, y0 + 30),
                        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2, mutation_scale=8))
            ax.text(cx + 105, y0 + 18, "$+x$", color=GREEN, fontsize=7.5, ha="center")
    handles = [Line2D([], [], color=GREEN, ls=(0, (3, 2)), lw=0.9, label="vertical through the drone"),
               Line2D([], [], color=ORANGE, lw=1.4, label="drone to bead (tracked)"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec=GREEN, label="drone centre"),
               Line2D([], [], marker="o", ls="none", mfc="none", mec=TEAL, ms=7, label="bead")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=7)
    return save(fig, "fig_hw_sequence")


# ------------------------------------------------------------------ camera vs twin
def fig_hw_camera():
    track = pd.read_csv(RESULTS / "video_track_bead_black.csv")
    vi = video_info()
    off = vi["offset_s"]
    t0 = t0_of(VIDEO_FLIGHT)
    rec = pd.read_csv(RESULTS / f"reconstruction_{VIDEO_FLIGHT}.csv", index_col=0)
    tp = rec.index.to_numpy() - t0
    thx = np.degrees(rec["theta_x"].to_numpy())
    sd = np.degrees(rec["theta_x_std"].to_numpy())
    cam_t = track.t_video_s.to_numpy() - off
    cam = track.angle_deg.to_numpy()
    cam_on_twin = np.interp(tp, cam_t, cam)
    r_x = float(np.corrcoef(cam_on_twin, thx)[0, 1])
    slope, icpt = np.polyfit(thx, cam_on_twin, 1)
    rmse = float(np.sqrt(np.mean((cam_on_twin - thx) ** 2)))
    windows = json.loads((SESSION / VIDEO_FLIGHT / "meta.json").read_text())["protocol"]["windows"]

    fig = plt.figure(figsize=(FULL, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.42)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, :2])
    c = fig.add_subplot(gs[1, 2])

    def shade(ax):
        for (s, e) in windows["nudge"]:
            ax.axvspan(s, e, color=ORANGE, alpha=0.13, lw=0)
        (s, e), = windows["mass"]
        ax.axvspan(s, e, color=GREEN, alpha=0.07, lw=0)

    for ax, (lo, hi) in ((a, (6.0, 24.4)), (b, (9.5, 15.0))):
        shade(ax)
        sel = (tp >= lo) & (tp <= hi)
        ax.fill_between(tp[sel], (thx - 2 * sd)[sel], (thx + 2 * sd)[sel], color=COLORS["band"],
                        alpha=0.22, lw=0)
        ax.plot(tp[sel], thx[sel], color=COLORS["twin"], lw=1.1)
        cs = (cam_t >= lo) & (cam_t <= hi)
        ax.plot(cam_t[cs], cam[cs], color=REAL, lw=0.8, ls=(0, (4, 1.5)) if ax is a else "-",
                marker="" if ax is a else ".", ms=2.2)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(r"protocol time $t$ (s)")
        ax.set_ylabel(r"swing angle (deg)")
    a.text(8.0, a.get_ylim()[1] * 0.98, "hover", color=GREEN, fontsize=7, ha="center", va="top")
    for s, e in windows["nudge"]:
        a.text((s + e) / 2, a.get_ylim()[1] * 0.98, "nudge", color=ORANGE, fontsize=7, ha="center",
               va="top")
    a.legend(handles=[Line2D([], [], color=REAL, lw=0.8, ls=(0, (4, 1.5)), label="camera (optical tracking, 60 fps)"),
                      Line2D([], [], color=COLORS["twin"], lw=1.1, label=r"twin reconstruction $\hat\theta_x$ (IMU, attitude, velocity)"),
                      Patch(color=COLORS["band"], alpha=0.22, label=r"twin $\pm2\sigma$")],
             loc="lower center", ncol=3, fontsize=6.9, bbox_to_anchor=(0.5, -0.01))
    a.set_ylim(-33, 25)
    a.set_yticks([-20, -10, 0, 10, 20])
    panel_label(a, "(a)")
    panel_label(b, "(b)")
    b.set_title("zoom: first nudge and free swing", fontsize=8, pad=3)
    c.plot([-25, 25], [-25, 25], color=COLORS["grey"], lw=0.8, ls=(0, (3, 2)))
    c.scatter(thx[::3], cam_on_twin[::3], s=2.0, color=TEAL, alpha=0.45, lw=0)
    xx = np.array([-25, 25])
    c.plot(xx, slope * xx + icpt, color=ORANGE, lw=1.1)
    c.set_xlim(-25, 25)
    c.set_ylim(-25, 25)
    c.set_aspect("equal")
    c.set_xlabel(r"twin $\hat\theta_x$ (deg)")
    c.set_ylabel(r"camera (deg)")
    c.text(-23, 22, f"$r$ = {r_x:.3f}\nslope {slope:.2f}\nRMS diff. {rmse:.1f}$^\\circ$",
           fontsize=6.8, va="top")
    panel_label(c, "(c)")
    out = save(fig, "fig_hw_camera")
    return out, {"r_theta_x": r_x, "slope": float(slope), "intercept": float(icpt), "rms_diff_deg": rmse}


# ------------------------------------------------------------------ identification
def fig_hw_identification():
    R = results()["identify"]
    rows = R["flights"]
    mo = R["mass_only"][0]
    cases = [(LABEL[r["flight"]], r["mass_g"], r["mass_std_g"], r["bead_g"]) for r in rows[:2]] + \
        [("9 g, hover only", mo["mass_g"], mo["mass_std_g"], mo["bead_g"])] + \
        [(LABEL[r["flight"]], r["mass_g"], r["mass_std_g"], r["bead_g"]) for r in rows[2:]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"wspace": 0.32,
                                                                         "width_ratios": [1.25, 1]})
    for i, (lab, m, s, truth) in enumerate(cases):
        col = GREEN if truth == 4.0 else TEAL
        a.errorbar(i, m, yerr=1.96 * s, fmt="o", ms=4.2, color=col, mfc="white", mew=1.2,
                   elinewidth=1.0, capsize=2.5)
        a.hlines(truth, i - 0.32, i + 0.32, color=ORANGE, lw=1.6)
    a.set_xticks(range(len(cases)), [c[0] for c in cases], rotation=20, ha="right")
    a.set_ylabel(r"payload mass $m_p$ (g)")
    a.set_ylim(0, 11.5)
    a.set_xlim(-0.6, len(cases) - 0.4)
    a.legend(handles=[Line2D([], [], color=ORANGE, lw=1.6, label="scale"),
                      Line2D([], [], marker="o", color=COLORS["grey"], mfc="white", ls="none",
                             label=r"twin, 95 % interval")], loc="lower right", fontsize=7)
    panel_label(a, "(a)")
    for i, r in enumerate(rows):
        col = GREEN if r["bead_g"] == 4.0 else TEAL
        lo, hi = r["length_95_lo_m"], r["length_95_hi_m"]
        b.errorbar(i, 100 * r["length_eff_m"], yerr=[[100 * (r["length_eff_m"] - lo)],
                                                      [100 * (hi - r["length_eff_m"])]],
                   fmt="s", ms=4.0, color=col, mfc="white", mew=1.2, elinewidth=1.0, capsize=2.5)
        b.hlines(100 * r["hanging_length_m"], i - 0.32, i + 0.32, color=ORANGE, lw=1.6)
        b.text(i, 100 * lo - 0.5, f"{r['length_ratio']:.2f}", fontsize=6.8, ha="center", va="top",
               color=col)
    b.set_xticks(range(len(rows)), [LABEL[r["flight"]] for r in rows], rotation=20, ha="right")
    b.set_ylabel(r"cable length (cm)")
    b.set_ylim(13.5, 21.5)
    b.set_xlim(-0.6, len(rows) - 0.4)
    b.legend(handles=[Line2D([], [], color=ORANGE, lw=1.6, label="hanging length (ruler)"),
                      Line2D([], [], marker="s", color=COLORS["grey"], mfc="white", ls="none",
                             label=r"twin $L_{\mathrm{eff}}$, 95 % interval")],
             loc="upper right", fontsize=7, bbox_to_anchor=(1.0, 1.08))
    b.text(0.02, 0.03, r"numbers: $L_{\mathrm{eff}}/L$", transform=b.transAxes, fontsize=6.8,
           color="#555")
    panel_label(b, "(b)")
    return save(fig, "fig_hw_identification")


# ------------------------------------------------------------------ model update
def fig_hw_model_update():
    R = results()
    real = {r["flight"]: r for r in R["identify"]["flights"]}
    means = R["simcompare"]["means"]
    flights = list(real)
    names = [LABEL[f] for f in flights]
    x = np.arange(len(flights))
    w = 0.26
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.5), gridspec_kw={"wspace": 0.42})
    # (a) hover rotor speed error, including the no-payload calibration hover
    cal_real = R["identify"]["calibration"]["hover_rpm"]
    cal_v1 = means[flights[0]]["v1"]["calibration_hover_rpm"]
    cal_v2 = means[flights[0]]["v2_eff"]["calibration_hover_rpm"]
    err_v1 = [100 * (cal_v1 / cal_real - 1)] + [100 * (means[f]["v1"]["hover_rpm"] / real[f]["hover_rpm"] - 1) for f in flights]
    err_v2 = [100 * (cal_v2 / cal_real - 1)] + [100 * (means[f]["v2_eff"]["hover_rpm"] / real[f]["hover_rpm"] - 1) for f in flights]
    xa = np.arange(len(err_v1))
    a.bar(xa - w / 2, err_v1, w, color=V1, label="v1 (before the lab)")
    a.bar(xa + w / 2, err_v2, w, color=V2, label="v2 (updated)")
    a.axhline(0, color="black", lw=0.6)
    a.set_xticks(xa, ["no payload"] + names, rotation=30, ha="right")
    a.set_ylabel(r"hover rotor speed error (%)")
    a.set_ylim(-5, 2.5)
    a.legend(loc="upper left", fontsize=6.8)
    panel_label(a, "(a)")
    # (b) identified swing excitation q (log scale)
    qr = [real[f]["q"] for f in flights]
    q1 = [means[f]["v1"]["q"] for f in flights]
    b.bar(x - w / 2, qr, w, color=REAL, label="real flight")
    b.bar(x + w / 2, q1, w, color=V1, label="v1 simulation")
    b.set_yscale("log")
    b.set_ylim(1e-3, 2)
    b.set_xticks(x, names, rotation=30, ha="right")
    b.set_ylabel(r"identified excitation $q$ (rad$^2$ s$^{-3}$)")
    b.legend(loc="upper right", fontsize=6.8)
    b.text(1.5, 0.05, r"$\times$" + f"{np.mean(qr) / np.mean(q1):.0f}", fontsize=9, ha="center",
           color=ORANGE)
    panel_label(b, "(b)")
    # (c) ambient swing level
    amb_r = [real[f]["ambient_swing_rms_deg"] for f in flights]
    amb_1 = [means[f]["v1"]["ambient_swing_rms_deg"] for f in flights]
    amb_2 = [means[f]["v2_eff"]["ambient_swing_rms_deg"] for f in flights]
    sd_1 = [means[f]["v1"]["ambient_swing_rms_deg_sd"] for f in flights]
    sd_2 = [means[f]["v2_eff"]["ambient_swing_rms_deg_sd"] for f in flights]
    c.bar(x - w, amb_r, w, color=REAL, label="real (twin)")
    c.bar(x, amb_1, w, color=V1, yerr=sd_1, error_kw=dict(lw=0.7, capsize=1.5), label="v1")
    c.bar(x + w, amb_2, w, color=V2, yerr=sd_2, error_kw=dict(lw=0.7, capsize=1.5), label="v2")
    c.set_xticks(x, names, rotation=30, ha="right")
    c.set_ylabel(r"ambient swing, RMS (deg)")
    c.set_ylim(0, 17.5)
    c.legend(loc="upper center", fontsize=6.8, ncol=3, columnspacing=0.8, handlelength=1.2)
    panel_label(c, "(c)")
    return save(fig, "fig_hw_model_update")


# ------------------------------------------------------------------ spectra
def fig_hw_spectra():
    R = results()
    f = np.array(R["identify"]["psd_grid_hz"])
    real = {r["flight"]: r for r in R["identify"]["flights"]}
    means = R["simcompare"]["means"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.35), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, fl, letter in zip(axes, ("identify_164616", "identify_170358"), "ab"):
        ax.semilogy(f, R["identify"]["psd"][fl], color=REAL, lw=1.3, label="real flight")
        ax.semilogy(f, means[fl]["v1"]["psd"], color=V1, lw=1.0, ls=(0, (4, 1.5)), label="v1 simulation")
        ax.semilogy(f, means[fl]["v2_eff"]["psd"], color=V2, lw=1.1, label="v2 simulation")
        f_hang = real[fl]["f_fixed_pivot_hanging_hz"]
        ax.axvline(f_hang, color=ORANGE, lw=0.8, ls=(0, (2, 2)))
        ax.text(f_hang + 0.04, 3e-1, r"$\frac{1}{2\pi}\sqrt{g/L}$", color=ORANGE, fontsize=8)
        ax.set_xlim(0.2, 3.0)
        ax.set_ylim(1e-4, 1)
        ax.set_xlabel(r"frequency $f$ (Hz)")
        ax.set_title(f"({letter}) {LABEL[fl]}, $L$ = {real[fl]['hanging_length_m']:.2f} m", fontsize=8,
                     pad=3)
    axes[0].set_ylabel(r"PSD of $f_{b,x}+f_{b,y}$ ((m s$^{-2}$)$^2$/Hz)")
    axes[1].legend(loc="upper right", fontsize=6.9)
    return save(fig, "fig_hw_spectra")


# ------------------------------------------------------------------ forecast
def fig_hw_forecast():
    F = results()["forecast"]
    cases = {(c["model"], c["flight"]): c for c in F["cases"]}
    flights = [c["flight"] for c in F["cases"] if c["model"] == "v1"]
    fig, ax = plt.subplots(figsize=(FULL, 2.7))
    xt, xl = [], []
    k = 0
    for fl in flights:
        for m in (0, 1):  # out, back
            xc = k * 1.0
            for dx, model, col in ((-0.17, "v1", V1), (0.17, "v2", V2)):
                c = cases[(model, fl)]
                p = np.asarray(c["forecast_peaks_deg"])
                q05, q25, q50, q75, q95 = np.quantile(p, [0.05, 0.25, 0.5, 0.75, 0.95])
                ax.add_patch(Rectangle((xc + dx - 0.12, q25), 0.24, q75 - q25, fc=col, ec=col,
                                       alpha=0.35 if model == "v1" else 0.45, lw=0.8))
                ax.vlines(xc + dx, q05, q25, color=col, lw=1.0)
                ax.vlines(xc + dx, q75, q95, color=col, lw=1.0)
                ax.hlines([q05, q95], xc + dx - 0.07, xc + dx + 0.07, color=col, lw=1.0)
                ax.hlines(q50, xc + dx - 0.12, xc + dx + 0.12, color=col if model == "v2" else "#555",
                          lw=1.4)
            c = cases[("v2", fl)]
            yr, ys = c["real_peaks_deg"][m], c["real_peaks_std_deg"][m]
            ax.errorbar(xc, yr, yerr=2 * ys, fmt="D", ms=4.6, color=ORANGE, mec="black", mew=0.5,
                        elinewidth=1.0, capsize=2, zorder=5)
            xt.append(xc)
            xl.append("out" if m == 0 else "back")
            k += 1
        ax.axvline(k - 0.5, color="#d9d8d4", lw=0.8)
        c = cases[("v2", fl)]
        ax.text(k - 1.5, -0.105, f"{LABEL[fl]}\n{c['distance_m']:.2f} m in {c['duration_s']:.1f} s",
                transform=blended_transform_factory(ax.transData, ax.transAxes), ha="center",
                va="top", fontsize=7.0, linespacing=1.2)
    ax.set_xticks(xt, xl, fontsize=7.0)
    ax.set_xlim(-0.6, k - 0.4)
    ax.set_ylim(0, 35)
    ax.set_ylabel(r"peak swing $\theta_{\max}$ (deg)")
    s = F["summary"]
    ax.legend(handles=[Patch(fc=V1, alpha=0.35, label=f"v1 forecast (before the lab): {s['v1']['inside_90']} of {s['v1']['n_real_moves']} inside 90 %"),
                       Patch(fc=V2, alpha=0.45, label=f"v2 forecast (updated): {s['v2']['inside_90']} of {s['v2']['n_real_moves']} inside 90 %"),
                       Line2D([], [], marker="D", color=ORANGE, mec="black", mew=0.5, ls="none",
                              label=r"real peak (twin reconstruction, $\pm2\sigma$)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.9, ncol=3,
              columnspacing=1.0, handlelength=1.4)
    return save(fig, "fig_hw_forecast")


FIGURES = {f.__name__: f for f in (fig_hw_setup, fig_hw_sequence, fig_hw_camera,
                                    fig_hw_identification, fig_hw_model_update, fig_hw_spectra,
                                    fig_hw_forecast)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    apply_latex()
    extra = {}
    for name in args.only or FIGURES:
        out = FIGURES[name]()
        if isinstance(out, tuple):
            out, numbers = out
            extra[name] = numbers
        print(out)
    if extra:
        path = RESULTS / "figure_numbers.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(old | extra, indent=2))
        print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
