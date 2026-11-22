"""Final-report figures of the decision layer and the swing-forecast surrogate.

Every number drawn or written on a figure is read here from the stored results, or recomputed
here with the project's own code (``twin_core.decision``, ``twin_core.surrogate``); nothing is
typed in. The ``*_data`` functions return those numbers (``tests/test_report_figures_decision.py``
checks them against the stored sources); the ``fig_*`` functions draw them in the report style
(``report_style.py``) to ``<Project>/report/figures/<name>.pdf`` and ``.png``.

    .venv/Scripts/python experiments/report_figures_decision.py                  # every figure
    .venv/Scripts/python experiments/report_figures_decision.py --only fig_trade_delivery
    .venv/Scripts/python experiments/report_figures_decision.py --recompute      # redo the runs

Figures and sources:
  fig_shaping_example         noise-free 1 m move, 6.5 g on 0.30 m, unshaped / ZV / ZVD in the same
                              move time; simulated here (3 flights + the closed-loop shaper fit,
                              ~10 s); peaks and delivery times equal all_candidates.csv
  fig_surrogate_accuracy      GP surrogate vs exact simulation, held-out test set
                              (data/sim/surrogate/design.parquet + forecaster.pkl)
  fig_surrogate_pareto        speed vs accuracy of the model families
                              (docs/surrogate/results/speed_accuracy.csv, summary.json)
  fig_decision_example        the closed-loop validation's decision
                              (data/sim/decision_closed_loop/decision_candidates.csv)
  fig_closed_loop_validation  forecast vs realised (closed_loop_validation*.json); the 100
                              confirmation samples, the 8 forecast delivery runs and the realised
                              noise-free flight are re-flown once with the same seeds (~2 min on
                              2 workers) and cached in report/figures/data/
  fig_trade_frontier          noise-free swing-delivery frontier + noisy p95 (all_candidates.csv)
  fig_trade_delivery          delivery at equal safety, assumed and half noise
                              (trade_study_results.csv of both studies)
  fig_noise_floor             noise-free vs noisy peak swing of the plain move
                              (all_candidates.csv, extra_forecasts.json of both studies)
  fig_design_residual         residual swing after a ZV move in 2 s by shaper design
                              (all_candidates.csv)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))  # report_style, decision_trade_study

from report_style import COLORS, FULL, HALF, OUT, REPO, apply, panel_label, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (report_style selected the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from twin_core.decision.decide import A_MAX, CONFIDENCE, N_MIN, SWING_LIMIT_DEG  # noqa: E402

DATA = REPO / "data" / "sim"
TS = DATA / "decision_trade_study"  # assumed in-flight sensor noise
TS_HALF = DATA / "decision_trade_study_noise0.5"  # half the position/velocity-estimate noise
CL = DATA / "decision_closed_loop"
SUR = DATA / "surrogate"
SUR_RES = REPO / "docs" / "surrogate" / "results"
HEADLINE = REPO / "docs" / "decision" / "trade_study_headline.csv"
CACHE = OUT / "data"  # re-flown runs of fig_closed_loop_validation
P_MAX = 1.0 - CONFIDENCE  # 0.05: the admissible exceedance probability

# strategies of the trade study: label and colour (the same in every figure)
STRATEGY = {
    "fixed": ("fixed duration (status quo)", COLORS["fixed"]),
    "unshaped": ("twin plain", COLORS["unshaped"]),
    "zv_cl": ("twin ZV", COLORS["zv"]),
    "zvd_cl": ("twin ZVD", COLORS["zvd"]),
    "zv_ruler": ("ruler ZV", COLORS["ruler"]),
    "zv_formula": ("twin-formula ZV", COLORS["formula"]),
}
SHAPER_STRATEGY = {"none": "unshaped", "zv": "zv_cl", "zvd": "zvd_cl"}
SHAPER_NAME = {"none": "plain", "zv": "ZV", "zvd": "ZVD"}
TWIN_OPTIONS = ("unshaped", "zv_cl", "zvd_cl")


# ============================================================================= helpers
def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_id(mass_g: float, length_m: float, distance_m: float = 1.0) -> str:
    return f"m{mass_g:g}g_L{length_m:g}m_D{distance_m:g}m"


def limit_line(ax, value=SWING_LIMIT_DEG, axis="y", label=None, **kw):
    style = dict(color=COLORS["limit"], ls=":", lw=1.1, zorder=1.5)
    style.update(kw)
    line = (ax.axhline if axis == "y" else ax.axvline)(value, **style)
    if label:
        line.set_label(label)
    return line


def _pct(x: float, nd: int = 1) -> str:
    """Signed percentage with a typographic minus."""
    return f"{x:+.{nd}f} %".replace("-", "−")


def _route_from_dict(r: dict):
    from twin_core.decision.routes import RouteSpec

    return RouteSpec(tuple(r["start"]), tuple(r["goal"]), r["duration_s"], r["shaper"],
                     r["omega_n_rad_s"], r["zeta"], r.get("yaw_rad", 0.0))


def _config():
    from decision_trade_study import CONFIG_PATH
    from twin_core.models.params import load_config

    return load_config(CONFIG_PATH)


def candidates(noise: str = "assumed") -> pd.DataFrame:
    return pd.read_csv((TS if noise == "assumed" else TS_HALF) / "all_candidates.csv")


def results(noise: str = "assumed") -> pd.DataFrame:
    return pd.read_csv((TS if noise == "assumed" else TS_HALF) / "trade_study_results.csv")


# ============================================================================= B1 shaping example
def shaping_example_data(duration: float = 2.0, mass_g: float = 6.5, length_m: float = 0.3,
                         distance_m: float = 1.0) -> dict:
    """Noise-free flights of the three twin routes of one move time, at the trade study's belief
    mean, scored exactly as the trade study's noise-free screen (peak from the route start to
    2 s after the reference stops; delivery time of ``simulate_outcome``)."""
    from decision_trade_study import HEIGHT, belief_for
    from twin_core.decision.forecast import SWING_WINDOW_S
    from twin_core.decision.metrics import peak_swing_deg, total_swing_deg
    from twin_core.decision.routes import RouteSpec
    from twin_core.decision.shaping import design_shaper
    from twin_core.decision.simulate import LEAD_S, simulate_outcome

    config = _config()
    belief = belief_for(config, mass_g / 1e3, length_m)
    design = design_shaper("closed_loop", belief, config=config)
    out = {"duration_s": duration, "case": case_id(mass_g, length_m, distance_m),
           "omega_n": design.omega_n, "zeta": float(design.zeta), "routes": {}}
    for shaper in ("none", "zv", "zvd"):
        shaped = shaper != "none"
        route = RouteSpec((0.0, 0.0, HEIGHT), (distance_m, 0.0, HEIGHT), duration, shaper,
                          design.omega_n if shaped else None, design.zeta if shaped else 0.0)
        outcome, res = simulate_outcome(config, route, belief.mass, belief.length, belief.damping,
                                        noise=None, return_result=True)
        truth = res.truth
        t_stop = LEAD_S + route.total_duration
        t = truth.index.to_numpy() - LEAD_S
        ref = np.array([route.reference(tt) for tt in t])  # (n, 3 [p v a], 3 [x y z])
        # the swing in the plane of the move (x): signed, so the oscillation reads as one
        planar = np.degrees(truth["theta_x"].to_numpy())
        other = np.degrees(truth["theta_y"].to_numpy())
        if np.max(np.abs(other)) > np.max(np.abs(planar)):
            planar, other = other, planar
        out["routes"][shaper] = {
            "t": t, "x_ref": ref[:, 0, 0], "a_ref": ref[:, 2, 0],
            "swing_signed_deg": planar, "swing_total_deg": total_swing_deg(truth),
            "peak_swing_deg": peak_swing_deg(truth, t0=LEAD_S, t1=t_stop + SWING_WINDOW_S),
            "delivery_s": outcome.delivery_time_s,
            "total_duration_s": route.total_duration,
            "peak_accel_mps2": float(np.max(np.abs(ref[:, 2, 0]))),
            "out_of_plane_max_deg": float(np.max(np.abs(other)))}
    return out


def fig_shaping_example(d: dict | None = None) -> dict:
    d = d or shaping_example_data()
    fig = plt.figure(figsize=(FULL, 2.55), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.45])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_s = fig.add_subplot(gs[:, 1], sharex=ax_x)
    for shaper, r in d["routes"].items():
        key = SHAPER_STRATEGY[shaper]
        c = STRATEGY[key][1]
        ax_x.plot(r["t"], r["x_ref"], color=c, lw=1.3)
        ax_a.plot(r["t"], r["a_ref"], color=c, lw=1.3)
        lab = (f"{SHAPER_NAME[shaper]}: peak {r['peak_swing_deg']:.1f}°, "
               f"delivered {r['delivery_s']:.2f} s")
        ax_s.plot(r["t"], r["swing_signed_deg"], color=c, lw=1.3, label=lab)
        # delivery: from here on within 10 cm of the goal and 2 deg of vertical
        ax_s.plot([r["delivery_s"]] * 2, [-3.2, 3.2], color=c, lw=2.2, solid_capstyle="butt")
    ax_s.axhspan(-2.0, 2.0, color=COLORS["light"], alpha=0.55, lw=0, zorder=0)
    ax_s.text(5.9, 2.25, "±2° delivery band", fontsize=6.8, color="#52514e", ha="right",
              va="bottom")
    for v in (SWING_LIMIT_DEG, -SWING_LIMIT_DEG):
        limit_line(ax_s, v)
    ax_s.text(5.9, SWING_LIMIT_DEG + 0.4, "15° limit", fontsize=6.8, color=COLORS["limit"],
              ha="right", va="bottom")
    ax_s.set_ylim(-19.5, 19.5)
    ax_s.set_xlim(-0.3, 6.0)
    ax_s.set_xlabel("time from the move start (s)")
    ax_s.set_ylabel("swing angle in the plane of the move (°)")
    handles, _ = ax_s.get_legend_handles_labels()
    handles.append(Line2D([], [], color=COLORS["grey"], marker="|", ms=8, mew=2.2, ls="none",
                          label="delivery time (10 cm, 2° from then on)"))
    ax_s.legend(handles=handles, loc="lower right", fontsize=6.8, handlelength=1.4,
                borderaxespad=0.2)
    for v in (A_MAX, -A_MAX):
        limit_line(ax_a, v)
    ax_a.text(5.9, A_MAX - 0.15, f"|a| ≤ {A_MAX:g} m/s²", fontsize=6.4, color=COLORS["limit"],
              ha="right", va="top")
    ax_a.set_ylim(-2.6, 2.6)
    ax_x.set_ylabel("ref. x (m)")
    ax_a.set_ylabel("ref. accel. (m/s²)")
    ax_a.set_xlabel("time from the move start (s)")
    ax_x.tick_params(labelbottom=False)
    ax_x.set_yticks([0, 0.5, 1.0])
    for ax, lab in ((ax_x, "(a)"), (ax_a, "(b)"), (ax_s, "(c)")):
        panel_label(ax, lab)
    save(fig, "fig_shaping_example")
    return {s: {"peak_swing_deg": r["peak_swing_deg"], "delivery_s": r["delivery_s"],
                "total_duration_s": r["total_duration_s"],
                "peak_accel_mps2": r["peak_accel_mps2"]} for s, r in d["routes"].items()} | {
        "omega_n": d["omega_n"], "zeta": d["zeta"], "duration_s": d["duration_s"]}


# ============================================================================= B2 surrogate parity
def surrogate_parity_data() -> dict:
    """The deployed GP surrogate (forecaster.pkl, posterior means) on the held-out test rows of
    the design (split 'test', never used for fitting or selection)."""
    from twin_core.decision.routes import SHAPERS
    from twin_core.surrogate.forecaster import SurrogateForecaster
    from twin_core.surrogate.train import arrays

    df = pd.read_parquet(SUR / "design.parquet")
    fc = SurrogateForecaster.load(SUR / "forecaster.pkl", noise=None)
    out = {"family": fc.meta.get("family"), "shapers": {}}
    sims = {"peak": [], "delivery": []}
    preds = {"peak": [], "delivery": []}
    for s in SHAPERS:
        X, peak, deliv, sub = arrays(df, s, "test")
        pk, _, dl, _ = fc.predict(s, X)
        if fc.models[s].delivery_after_route:
            dl = dl + sub["total_duration_s"].to_numpy()
        r = {"n": len(X), "peak_sim": peak, "peak_pred": pk, "delivery_sim": deliv,
             "delivery_pred": dl}
        for o, y, p in (("peak", peak, pk), ("delivery", deliv, dl)):
            r[f"rmse_{o}"] = float(np.sqrt(np.mean((p - y) ** 2)))
            r[f"r2_{o}"] = float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
            sims[o].append(y)
            preds[o].append(p)
        out["shapers"][s] = r
    for o in ("peak", "delivery"):
        y, p = np.concatenate(sims[o]), np.concatenate(preds[o])
        out[f"pooled_rmse_{o}"] = float(np.sqrt(np.mean((p - y) ** 2)))
        out[f"n_{o}"] = len(y)
    return out


def fig_surrogate_accuracy(d: dict | None = None) -> dict:
    d = d or surrogate_parity_data()
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.85), layout="constrained")
    specs = (("peak", "peak swing (°)", "°", 2), ("delivery", "delivery time (s)", " s", 2))
    for ax, (o, name, unit, nd) in zip(axes, specs):
        lo, hi = np.inf, -np.inf
        handles = []
        for s, r in d["shapers"].items():
            c = STRATEGY[SHAPER_STRATEGY[s]][1]
            y, p = r[f"{o}_sim"], r[f"{o}_pred"]
            lo, hi = min(lo, y.min(), p.min()), max(hi, y.max(), p.max())
            ax.scatter(y, p, s=7, color=c, alpha=0.75, lw=0, zorder=3)
            handles.append(Line2D([], [], ls="none", marker="o", ms=4, color=c,
                                  label=f"{SHAPER_NAME[s]} ({r['n']}): RMSE "
                                        f"{r[f'rmse_{o}']:.{nd}f}{unit}"))
        pad = 0.04 * (hi - lo)
        lim = (max(0.0, lo - pad), hi + pad)
        ax.plot(lim, lim, color=COLORS["grey"], lw=0.9, zorder=2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"exact simulation: {name}")
        ax.set_ylabel(f"GP surrogate: {name}")
        handles.append(Line2D([], [], ls="none", label=f"pooled ({d[f'n_{o}']}): RMSE "
                                                        f"{d[f'pooled_rmse_{o}']:.{nd}f}{unit}"))
        ax.legend(handles=handles, loc="upper left", fontsize=7, handletextpad=0.3,
                  borderaxespad=0.2)
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    save(fig, "fig_surrogate_accuracy")
    out = {s: {"rmse_peak": r["rmse_peak"], "rmse_delivery": r["rmse_delivery"], "n": r["n"]}
           for s, r in d["shapers"].items()}
    out.update({k: d[k] for k in ("pooled_rmse_peak", "pooled_rmse_delivery")})
    return out


# ============================================================================= B3 speed vs accuracy
FAMILY_STYLE = {  # model families are not strategies: neutral colours, GP (chosen) in green
    "poly": ("polynomial", COLORS["grey"], "s"),
    "rbf": ("cubic RBF", COLORS["truth"], "^"),
    "mlp": ("MLP", COLORS["teal"], "D"),
    "gp": ("GP", COLORS["green"], "o"),
}


def surrogate_pareto_data() -> dict:
    sa = pd.read_csv(SUR_RES / "speed_accuracy.csv")
    summary = _json(SUR_RES / "summary.json")
    op = summary["operating_point"]
    exact = sa[sa.family == "exact simulation"].iloc[0]
    chosen = sa[(sa.family == op["family"]) & (sa.n_train == op["n_train"])].iloc[0]
    return {"table": sa[sa.family != "exact simulation"].copy(),
            "exact_decision_s_1core": float(exact.decision_s),
            "exact_decision_s_4cores": float(exact.decision_4workers_s),
            "exact_per_forecast_s": float(exact.single_call_ms) / 1e3,
            "n_forecasts": int(exact.n_predictions),
            "chosen_family": op["family"], "chosen_n": int(op["n_train"]),
            "chosen_rmse_peak": float(chosen.rmse_peak),
            "chosen_rmse_delivery": float(chosen.rmse_delivery),
            "chosen_decision_s": float(chosen.decision_s),
            "deployed_decision_s": float(summary["deployed_timing"]["decision_s"])}


def fig_surrogate_pareto(d: dict | None = None) -> dict:
    d = d or surrogate_pareto_data()
    fig, ax = plt.subplots(figsize=(HALF, 2.45), layout="constrained")
    ax.axvspan(1.0, 2.0, color=COLORS["light"], alpha=0.6, lw=0, zorder=0)
    ax.text(1.42, 2.3, "budget\n1–2 s", fontsize=6.5, color="#52514e", ha="center", va="top")
    t = d["table"]
    for fam, (lab, c, mk) in FAMILY_STYLE.items():
        g = t[t.family == fam].sort_values("n_train")
        ax.plot(g.decision_s, g.rmse_peak, color=c, lw=1.0, marker=mk, ms=3.6,
                mfc=c if fam in ("gp", "mlp") else "white", mew=0.9, label=lab, zorder=3)
    ax.scatter([d["chosen_decision_s"]], [d["chosen_rmse_peak"]], s=95, facecolors="none",
               edgecolors=COLORS["truth"], lw=1.1, zorder=4)
    ax.annotate(f"chosen: GP, N = {d['chosen_n']}\n{d['chosen_rmse_peak']:.2f}°, "
                f"{d['chosen_decision_s']:.2f} s",
                (d["chosen_decision_s"], d["chosen_rmse_peak"]), xytext=(6, 18),
                textcoords="offset points", fontsize=6.8, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=COLORS["truth"], lw=0.6))
    ex = d["exact_decision_s_1core"]
    ax.scatter([ex], [0.0], marker="*", s=70, color=COLORS["truth"], zorder=5, clip_on=False)
    ax.annotate(f"exact simulation\n{ex:,.0f} s (1 core)", (ex, 0.0), xytext=(-4, 14),
                textcoords="offset points", fontsize=6.8, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.008, 1e5)
    ax.set_ylim(0, 2.45)
    ax.set_xlabel(f"time of one decision (s), {d['n_forecasts']} forecasts")
    ax.set_ylabel("test RMSE, peak swing (°)")
    ax.legend(loc="upper right", fontsize=6.8, handlelength=1.8, borderaxespad=0.2)
    save(fig, "fig_surrogate_pareto")
    return {k: v for k, v in d.items() if k != "table"}


# ============================================================================= B4 decision example
def decision_example_data() -> dict:
    c = pd.read_csv(CL / "decision_candidates.csv")
    v = _json(CL / "closed_loop_validation.json")
    sel = c[c.evaluated]
    passed = sel[sel.p_exceed <= P_MAX + 1e-12]
    confirmed = passed[passed.confirm_p_exceed.notna()]
    chosen = c[c.chosen].iloc[0]
    return {"table": c, "n_candidates": len(c), "n_accel_ok": int(c.accel_ok.sum()),
            "n_forecast": int(c.evaluated.sum()), "n_passed_selection": len(passed),
            "failed_confirmation": confirmed[confirmed.confirm_p_exceed > P_MAX + 1e-12][
                ["shaper", "duration_s", "p_exceed", "confirm_p_exceed",
                 "expected_delivery_s"]].reset_index(drop=True),
            "chosen_shaper": chosen.shaper, "chosen_duration_s": float(chosen.duration_s),
            "chosen_p_selection": float(chosen.p_exceed),
            "chosen_p_confirm": float(chosen.confirm_p_exceed),
            "chosen_expected_delivery_s": float(chosen.expected_delivery_s),
            "n_samples": v["decision"]["settings"]["n_samples"],
            "confirm_samples": v["decision"]["settings"]["confirm_samples"],
            "decision_p_exceed": v["decision"]["p_exceed"],
            "decision_expected_delivery_s": v["decision"]["expected_delivery_s"]}


def fig_decision_example(d: dict | None = None) -> dict:
    d = d or decision_example_data()
    c = d["table"]
    fig = plt.figure(figsize=(FULL, 4.35), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.9])
    top = [fig.add_subplot(gs[0, 0])]
    top += [fig.add_subplot(gs[0, j], sharey=top[0]) for j in (1, 2)]
    ylim = (0.015, 1.0)
    for ax, shaper, lab in zip(top, ("none", "zv", "zvd"), ("(a)", "(b)", "(c)")):
        col = STRATEGY[SHAPER_STRATEGY[shaper]][1]
        g = c[c.shaper == shaper].sort_values("duration_s")
        bad = g[~g.accel_ok]
        if len(bad):
            ax.axvspan(0.6, bad.duration_s.max() + 0.125, color=COLORS["light"], alpha=0.7, lw=0)
        slow = g[g.reason.str.startswith("not forecast")]
        if len(slow):
            ax.axvspan(slow.duration_s.min() - 0.125, 4.15, facecolor="none", hatch="////",
                       edgecolor=COLORS["light"], lw=0)
        scr = g[g.reason.str.startswith("screened out")]
        ax.scatter(scr.duration_s, np.full(len(scr), 0.62), marker="x", s=16,
                   color=COLORS["grey"], lw=1.0, zorder=3)
        ev = g[g.evaluated]
        ax.plot(ev.duration_s, ev.p_exceed, color=col, lw=1.0, marker="o", ms=3.6, zorder=3)
        cf = ev[ev.confirm_p_exceed.notna()]
        for _, r in cf.iterrows():
            ax.plot([r.duration_s] * 2, [r.p_exceed, r.confirm_p_exceed], color=col, lw=0.7,
                    ls="--", zorder=2)
        ok = cf.confirm_p_exceed <= P_MAX + 1e-12
        ax.scatter(cf.duration_s[~ok], cf.confirm_p_exceed[~ok], marker="D", s=20,
                   facecolors="white", edgecolors=col, lw=1.1, zorder=4)
        ax.scatter(cf.duration_s[ok], cf.confirm_p_exceed[ok], marker="D", s=20, color=col,
                   edgecolors=col, lw=1.1, zorder=4)
        ch = g[g.chosen]
        ax.scatter(ch.duration_s, ch.confirm_p_exceed, s=110, facecolors="none",
                   edgecolors=COLORS["truth"], lw=1.1, zorder=5)
        limit_line(ax, P_MAX)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlim(0.6, 4.15)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_title(STRATEGY[SHAPER_STRATEGY[shaper]][0], loc="left", fontsize=8.5)
        ax.set_xlabel("move time $T_m$ (s)")
        panel_label(ax, lab)
    top[0].set_ylabel("P(peak swing > 15°)")
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    top[0].set_yticks(ticks, [f"{x:g}" for x in ticks])
    top[0].yaxis.set_minor_formatter(plt.NullFormatter())
    for ax in top[1:]:
        ax.tick_params(labelleft=False)
    for ax in top:
        ax.text(0.68, 0.019, "|a| > 2 m/s²", rotation=90, fontsize=6.3, color="#52514e",
                ha="left", va="bottom")

    # (d) every candidate that passed the 40-sample selection, at its expected delivery time
    ax = fig.add_subplot(gs[1, :2])
    p = c[c.evaluated & (c.p_exceed <= P_MAX + 1e-12)].sort_values("expected_delivery_s")
    xs = p.expected_delivery_s.to_numpy()
    for i, (_, r) in enumerate(p.iterrows()):
        col = STRATEGY[SHAPER_STRATEGY[r.shaper]][1]
        x = r.expected_delivery_s
        ax.plot([x, x], [r.p_exceed, r.confirm_p_exceed], color=col, lw=0.7, ls="--", zorder=2)
        ax.scatter([x], [r.p_exceed], marker="o", s=14, color=col, zorder=3)
        passed = r.confirm_p_exceed <= P_MAX + 1e-12
        ax.scatter([x], [r.confirm_p_exceed], marker="D", s=24, lw=1.1, edgecolors=col,
                   facecolors=col if passed else "white", zorder=4)
        name = f"{SHAPER_NAME[r.shaper]} {r.duration_s:g} s"
        if r.chosen:
            ax.scatter([x], [r.confirm_p_exceed], s=120, facecolors="none",
                       edgecolors=COLORS["truth"], lw=1.1, zorder=5)
            continue  # labelled by the annotation below
        # neighbours closer than 0.06 s: label the left one on its left, the right one right
        near_left = i > 0 and x - xs[i - 1] < 0.06
        near_right = i < len(xs) - 1 and xs[i + 1] - x < 0.06
        if passed:
            ha, xo, yo = "left", 7, -1
        elif near_right and not near_left:
            ha, xo, yo = "right", -6, 0
        elif near_left:
            ha, xo, yo = "left", 6, 0
        elif i < len(xs) - 1 and bool(p.iloc[i + 1].chosen):
            ha, xo, yo = "right", -5, -8
        else:
            ha, xo, yo = "center", 0, 7
        ax.annotate(name + (" (slower)" if passed else ""), (x, r.confirm_p_exceed),
                    xytext=(xo, yo), textcoords="offset points", fontsize=6.6, ha=ha,
                    va="center" if yo <= 0 else "bottom", color="#333333")
    limit_line(ax, P_MAX)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 0.45)
    yt = [0.025, 0.05, 0.1, 0.2, 0.4]
    ax.set_yticks(yt, [f"{x:g}" for x in yt])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    lo, hi = p.expected_delivery_s.min(), p.expected_delivery_s.max()
    ax.set_xlim(lo - 0.1, hi + 0.17)
    ax.set_xlabel("expected delivery time (s) of the candidates that passed the selection")
    ax.set_ylabel("P(peak swing > 15°)")
    panel_label(ax, "(d)")
    ax.annotate(f"chosen: {SHAPER_NAME[d['chosen_shaper']]} {d['chosen_duration_s']:g} s\n"
                f"P = {d['chosen_p_confirm']:.3f}\nE[delivery] = "
                f"{d['chosen_expected_delivery_s']:.2f} s",
                (d["chosen_expected_delivery_s"], d["chosen_p_confirm"]), xytext=(-2, 38),
                textcoords="offset points", fontsize=6.8, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=COLORS["truth"], lw=0.6, shrinkB=6))

    # legend in the free cell
    lg = fig.add_subplot(gs[1, 2])
    lg.axis("off")
    k = COLORS["grey"]
    handles = [
        Line2D([], [], color=k, marker="o", ms=3.6, lw=1.0,
               label=f"selection ({d['n_samples']} samples)"),
        Line2D([], [], color=k, marker="D", ms=4.2, ls="none",
               label=f"confirmation ({d['confirm_samples']}\nindependent samples): passed"),
        Line2D([], [], color=k, marker="D", ms=4.2, ls="none", mfc="white",
               label="confirmation: failed"),
        Line2D([], [], color=COLORS["truth"], marker="o", ms=8.5, ls="none", mfc="none",
               label="chosen route"),
        Line2D([], [], color=COLORS["limit"], ls=":", lw=1.1, label=f"admissible: P ≤ {P_MAX:g}"),
        Line2D([], [], color=k, marker="x", ls="none", ms=4.5,
               label="screened out (noise-free\npeak > 15°)"),
        Patch(facecolor=COLORS["light"], alpha=0.7, label="|a| > 2 m/s² (not allowed)"),
        Patch(facecolor="white", edgecolor=COLORS["light"], hatch="////",
              label="not forecast (nominally\nslower than the choice)"),
    ]
    lg.legend(handles=handles, loc="center left", fontsize=6.8, handlelength=1.6,
              labelspacing=0.55, borderaxespad=0.0)
    save(fig, "fig_decision_example")
    out = {k: v for k, v in d.items() if k not in ("table", "failed_confirmation")}
    out["failed_confirmation"] = d["failed_confirmation"].to_dict("records")
    return out


# ============================================================================= B5 closed loop
def _ci95(k: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson interval, as decision_closed_loop.py computes it."""
    from scipy.stats import beta

    return (float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def closed_loop_recompute(workers: int = 2) -> dict:
    """Re-fly, with the seeds of the original run, what closed_loop_validation.json summarises
    but does not store: the chosen route's 100 confirmation samples, the 8 noise-free delivery
    runs of its selection forecast, and the realised noise-free flight (true payload,
    CrazyflieSim, uploaded trajectory)."""
    from twin_core.decision.api import PayloadBelief
    from twin_core.decision.decide import CONFIRM_SEED_OFFSET
    from twin_core.decision.execute import fly_route_in_crazyflie
    from twin_core.decision.forecast import SimulationForecaster
    from twin_core.decision.metrics import total_swing_deg
    from twin_core.decision.simulate import LEAD_S, SETTLE_S, simulate_outcome
    from twin_core.sensors.models import NOISE_PRESETS

    v = _json(CL / "closed_loop_validation.json")
    config = _config()
    noise = NOISE_PRESETS["assumed_inflight"]
    st = v["decision"]["settings"]
    belief = PayloadBelief(**v["decision"]["belief"])
    route = _route_from_dict(v["decision"]["route"])
    with SimulationForecaster(config, noise, workers=workers, delivery_samples=8,
                              early_stop=(st["swing_limit_deg"], 1.0 - st["confidence"])) as full:
        conf = full.forecast(route, belief, st["confirm_samples"],
                             np.random.default_rng(st["seed"] + CONFIRM_SEED_OFFSET))
    samples = belief.sample(st["n_samples"], np.random.default_rng(st["seed"]))[:8]
    fc_runs = []
    for m, L, b in samples:
        o, res = simulate_outcome(config, route, float(m), float(L), float(b), noise=None,
                                  return_result=True)
        fc_runs.append({"delivery_s": o.delivery_time_s,
                        "t": (res.truth.index.to_numpy() - LEAD_S).tolist(),
                        "swing_deg": total_swing_deg(res.truth).tolist()})
    tr = v["truth"]
    ex = fly_route_in_crazyflie(config, route, tr["mass_g"] / 1e3, tr["length_m"],
                                tr["damping_per_s"], noise=None, seed=0, lead_s=LEAD_S,
                                settle_s=SETTLE_S)
    return {"confirm_peak_deg": [float(x) for x in conf.peak_swing_deg],
            "confirm_stopped_early": bool(conf.stopped_early),
            "confirm_p_exceed": conf.p_exceed(st["swing_limit_deg"]),
            "confirm_swing_p95_deg": conf.swing_quantile(0.95),
            "forecast_delivery_runs": fc_runs,
            "realised_delivery_s": ex.outcome.delivery_time_s,
            "realised_t": (ex.truth.index.to_numpy() - ex.t_start).tolist(),
            "realised_swing_deg": total_swing_deg(ex.truth).tolist()}


def closed_loop_cached(recompute: bool = False, workers: int = 2) -> dict | None:
    path = CACHE / "closed_loop_recomputed.json"
    if recompute or not path.exists():
        t0 = time.perf_counter()
        print("re-flying the closed-loop forecast runs (~2 min) ...", flush=True)
        r = closed_loop_recompute(workers)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r), encoding="utf-8")
        print(f"  done in {time.perf_counter() - t0:.0f} s -> {path}", flush=True)
        return r
    return _json(path)


def closed_loop_data(recomputed: dict | None = None) -> dict:
    v = _json(CL / "closed_loop_validation.json")
    u = _json(CL / "closed_loop_validation_unconfirmed_120runs.json")
    lim = v["decision"]["settings"]["swing_limit_deg"]

    def summary(res: dict) -> dict:
        real = np.asarray(res["realised"]["peak_samples_deg"])
        sel = np.asarray(res["forecast"]["peak_samples_deg"])
        k = int(np.sum(real > lim))
        r = res["decision"]["route"]
        return {"route": f"{SHAPER_NAME[r['shaper']]} {r['duration_s']:g} s",
                "forecast_p_exceed": float(res["decision"]["p_exceed"]),
                "selection_peaks": sel, "selection_k": int(np.sum(sel > lim)),
                "selection_n": len(sel),
                "realised_peaks": real, "realised_k": k, "realised_n": len(real),
                "realised_p": k / len(real), "realised_ci": _ci95(k, len(real)),
                "stored_realised_p": res["realised"]["exceed_fraction"],
                "stored_ci": tuple(res["realised"]["exceed_fraction_95ci"])}

    out = {"confirmed": summary(v), "unconfirmed": summary(u), "limit": lim,
           "forecast_expected_delivery_s": v["forecast"]["expected_delivery_s"],
           "forecast_delivery_range_s": tuple(v["forecast"]["delivery_range_s"]),
           "realised_delivery_s": v["realised"]["delivery_time_noise_free_s"],
           "confirm_samples": v["forecast"]["confirm_samples"],
           "stored_confirm_p95_deg": v["forecast"]["confirm_swing_p95_deg"]}
    if recomputed is not None:
        cp = np.asarray(recomputed["confirm_peak_deg"])
        dl = np.array([r["delivery_s"] for r in recomputed["forecast_delivery_runs"]])
        out["recomputed"] = {
            "confirm_peaks": cp, "confirm_k": int(np.sum(cp > lim)), "confirm_n": len(cp),
            "confirm_p_exceed": float(np.mean(cp > lim)),
            "confirm_p50_deg": float(np.quantile(cp, 0.5)),
            "confirm_p95_deg": float(np.quantile(cp, 0.95)),
            "forecast_delivery_s": dl, "forecast_expected_delivery_s": float(dl.mean()),
            "realised_delivery_s": recomputed["realised_delivery_s"],
            "forecast_runs": recomputed["forecast_delivery_runs"],
            "realised_t": np.asarray(recomputed["realised_t"]),
            "realised_swing_deg": np.asarray(recomputed["realised_swing_deg"])}
    return out


def _exceedance(ax, x, **kw):
    """Empirical P(X > x) as a step curve (the tail the decision is about)."""
    x = np.sort(np.asarray(x))
    n = len(x)
    surv = 1.0 - np.arange(1, n + 1) / n
    keep = surv > 0  # the last step goes to 0, which a log axis cannot show
    ax.step(np.r_[x[0] - 1.0, x[keep]], np.r_[1.0, surv[keep]], where="post", **kw)


def fig_closed_loop_validation(d: dict | None = None) -> dict:
    d = d or closed_loop_data(closed_loop_cached())
    rc = d.get("recomputed")
    cfm, unc, lim = d["confirmed"], d["unconfirmed"], d["limit"]
    fig = plt.figure(figsize=(FULL, 2.45), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.15])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, j]) for j in range(3))

    # (a) peak swing of the chosen route: forecast vs realised, as exceedance curves
    if rc is not None:
        fpk, fk, fn = rc["confirm_peaks"], rc["confirm_k"], rc["confirm_n"]
    else:
        fpk, fk, fn = cfm["selection_peaks"], cfm["selection_k"], cfm["selection_n"]
    _exceedance(ax_a, fpk, color=COLORS["twin"], lw=1.3, label=f"forecast ({fn})")
    _exceedance(ax_a, cfm["realised_peaks"], color=COLORS["truth"], lw=1.3,
                label=f"realised ({cfm['realised_n']})")
    limit_line(ax_a, lim, axis="x")
    for p, col, txt, xy, ha in ((fk / fn, COLORS["twin"], f"{fk / fn:.3f} ({fk}/{fn})",
                                 (-5, -9), "right"),
                                (cfm["realised_p"], COLORS["truth"],
                                 f"{cfm['realised_p']:.3f} ({cfm['realised_k']}/"
                                 f"{cfm['realised_n']})", (5, 6), "left")):
        ax_a.scatter([lim], [p], s=14, color=col, zorder=5)
        ax_a.annotate(txt, (lim, p), xytext=xy, textcoords="offset points", ha=ha,
                      va="center", fontsize=6.6, color=col)
    ax_a.set_yscale("log")
    ax_a.set_xlim(5, 19)
    ax_a.set_ylim(0.007, 1.3)
    yt = [0.01, 0.05, 0.1, 0.5, 1.0]
    ax_a.set_yticks(yt, [f"{x:g}" for x in yt])
    ax_a.yaxis.set_minor_formatter(plt.NullFormatter())
    ax_a.set_xlabel("peak swing x (°)")
    ax_a.set_ylabel("P(peak swing > x)")
    ax_a.legend(loc="upper right", fontsize=6.4, handlelength=1.3, borderaxespad=0.1)
    panel_label(ax_a, "(a)")

    # (b) exceedance, forecast vs realised (95 % CI), without and with the confirmation
    rows = [(cfm, f"with the\nconfirmation\n({cfm['route']})"),
            (unc, f"first version,\nno confirmation\n({unc['route']})")]
    for i, (s, _) in enumerate(rows):
        lo, hi = s["realised_ci"]
        ax_b.plot([lo, hi], [i, i], color=COLORS["truth"], lw=1.1, solid_capstyle="butt")
        ax_b.scatter([s["realised_p"]], [i], color=COLORS["truth"], s=18, zorder=4,
                     label="realised, 95 % CI" if i == 0 else None)
        ax_b.scatter([s["forecast_p_exceed"]], [i], marker="D", s=20, color=COLORS["twin"],
                     edgecolors="white", lw=0.5, zorder=5, label="forecast" if i == 0 else None)
        ax_b.text(s["realised_p"], i + 0.13, f"{s['realised_p']:.3f}", fontsize=6.6,
                  ha="center", va="bottom")
    limit_line(ax_b, P_MAX, axis="x")
    ax_b.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=6.6)
    ax_b.set_ylim(-0.5, 1.95)
    ax_b.set_xlim(0, 0.25)
    ax_b.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25], ["0", "0.05", "0.1", "0.15", "0.2", ""])
    ax_b.set_xlabel("P(peak swing > 15°)")
    ax_b.grid(axis="y", visible=False)
    ax_b.legend(loc="upper right", fontsize=6.4, handletextpad=0.2, borderaxespad=0.1)
    panel_label(ax_b, "(b)")

    # (c) noise-free swing of the chosen route: the delivery time
    if rc is not None:
        for j, r in enumerate(rc["forecast_runs"]):
            ax_c.plot(r["t"], r["swing_deg"], color=COLORS["twin"], lw=0.9, alpha=0.6,
                      label=f"forecast, {len(rc['forecast_runs'])} belief samples" if j == 0
                      else None)
        ax_c.plot(rc["realised_t"], rc["realised_swing_deg"], color=COLORS["truth"], lw=1.0,
                  ls=(0, (3, 2)), label="realised, true payload")
        ax_c.axhspan(0, 2.0, color=COLORS["light"], alpha=0.55, lw=0, zorder=0)
        ax_c.axvline(rc["forecast_expected_delivery_s"], color=COLORS["grey"], lw=0.8,
                     zorder=1)
        ax_c.set_xlim(0, 6)
        ax_c.set_ylim(0, 8.2)
        ax_c.text(5.9, 2.12, "2° band", fontsize=6.6, color="#52514e", ha="right", va="bottom")
        ax_c.text(rc["forecast_expected_delivery_s"] + 0.12, 5.5,
                  f"delivered\nforecast {rc['forecast_expected_delivery_s']:.2f} s\n"
                  f"realised {rc['realised_delivery_s']:.2f} s", fontsize=6.6, va="top")
        ax_c.set_xlabel("time from the move start (s)")
        ax_c.set_ylabel("noise-free swing (°)")
        ax_c.legend(loc="upper left", fontsize=6.4, handlelength=1.6, borderaxespad=0.1)
    panel_label(ax_c, "(c)")
    save(fig, "fig_closed_loop_validation")
    out = {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)}
           for k, v in d.items() if k in ("confirmed", "unconfirmed")}
    if rc is not None:
        out["recomputed"] = {k: v for k, v in rc.items()
                             if not isinstance(v, (np.ndarray, list))}
    out["realised_delivery_s"] = d["realised_delivery_s"]
    out["forecast_expected_delivery_s"] = d["forecast_expected_delivery_s"]
    return out


# ============================================================================= B6 frontier
FRONTIER_CASES = (case_id(6.5, 0.3), case_id(6.5, 0.4))
FRONTIER_STRATEGIES = ("unshaped", "zv_cl", "zvd_cl", "zv_ruler")


def trade_frontier_data(cases=FRONTIER_CASES) -> dict:
    c = candidates("assumed")
    out = {}
    for cid in cases:
        per = {}
        for k in FRONTIER_STRATEGIES:
            g = c[(c.case == cid) & (c.strategy == k) & c.accel_ok].sort_values("duration_s")
            line = g[g.nominal_peak_swing_deg.notna()]
            full = g[g.evaluated & ~g.stopped_early.astype(bool)]
            per[k] = {"duration_s": line.duration_s.to_numpy(),
                      "delivery_s": line.nominal_delivery_s.to_numpy(),
                      "peak_deg": line.nominal_peak_swing_deg.to_numpy(),
                      "noisy_delivery_s": full.nominal_delivery_s.to_numpy(),
                      "noisy_p95_deg": full.swing_p95_deg.to_numpy(),
                      "noisy_duration_s": full.duration_s.to_numpy(),
                      "chosen": full.chosen.astype(bool).to_numpy()}
        out[cid] = per
    return out


def fig_trade_frontier(d: dict | None = None) -> dict:
    d = d or trade_frontier_data()
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.75), sharey=True, layout="constrained")
    xmax = 4.35
    notes = {}
    for ax, (cid, per), lab in zip(axes, d.items(), ("(a)", "(b)")):
        for k, r in per.items():
            col = STRATEGY[k][1]
            x, y = r["delivery_s"], r["peak_deg"]
            ax.plot(x, y, color=col, lw=1.1, marker="o", ms=2.6, zorder=3)
            off = x > xmax
            for xi, yi, ti in zip(x[off], y[off], r["duration_s"][off]):
                notes.setdefault(cid, []).append((k, ti, xi, yi))
            nx, ny, ch = r["noisy_delivery_s"], r["noisy_p95_deg"], r["chosen"]
            ax.scatter(nx[~ch], ny[~ch], marker="D", s=17, facecolors="white", edgecolors=col,
                       lw=1.0, zorder=4)
            ax.scatter(nx[ch], ny[ch], marker="D", s=19, color=col, edgecolors=col, lw=1.0,
                       zorder=5)
        limit_line(ax, SWING_LIMIT_DEG)
        ax.set_xlim(2.3, xmax)
        ax.set_ylim(0, 22.5)
        m, L = cid[1:].split("g_L")[0], cid.split("_L")[1].split("m_")[0]
        ax.set_title(f"{m} g on {L} m, 1 m move", loc="left", fontsize=8.5)
        ax.set_xlabel("delivery time (s)")
        panel_label(ax, lab)
        if notes.get(cid):  # points beyond the delivery axis, listed instead of drawn
            lines = ["off scale (T: delivery, peak):"] + [
                f"{STRATEGY[k][0]} {ti:g} s: {xi:.2f} s, {yi:.1f}°"
                for k, ti, xi, yi in notes[cid]]
            ax.text(0.03, 0.98, "\n".join(lines), transform=ax.transAxes, fontsize=6.3,
                    color="#52514e", va="top", ha="left", linespacing=1.15)
    axes[0].set_ylabel("peak swing (°)")
    handles = [Line2D([], [], color=STRATEGY[k][1], marker="o", ms=2.6, lw=1.1,
                      label=STRATEGY[k][0]) for k in FRONTIER_STRATEGIES]
    handles += [Line2D([], [], color=COLORS["grey"], marker="D", ms=4, ls="none", mfc="white",
                       label="p95 with sensor noise"),
                Line2D([], [], color=COLORS["grey"], marker="D", ms=4, ls="none",
                       label="p95, strategy's choice")]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=6.8,
               handlelength=1.5, columnspacing=1.0)
    save(fig, "fig_trade_frontier")
    return {cid: {k: {"min_noisy_p95_deg": float(np.min(r["noisy_p95_deg"]))
                      if len(r["noisy_p95_deg"]) else None,
                      "n_points": len(r["delivery_s"])} for k, r in per.items()}
            for cid, per in d.items()} | {"off_scale": notes}


# ============================================================================= B7 delivery
DELIVERY_STRATEGIES = ("unshaped", "zv_cl", "zvd_cl", "zv_ruler")


def trade_delivery_data() -> dict:
    out = {}
    for noise in ("assumed", "half"):
        r = results(noise)
        r = r[r.distance_m == 1.0]
        cases = []
        for cid, g in r.groupby("case", sort=False):
            g = g.set_index("strategy")
            row = g.iloc[0]
            e = {k: float(g.loc[k, "expected_delivery_s"]) if k in g.index else math.nan
                 for k in ("fixed",) + DELIVERY_STRATEGIES}
            twin = {k: e[k] for k in TWIN_OPTIONS if math.isfinite(e[k])}
            if row.thrust_to_weight < N_MIN:
                verdict = "thrust NO-GO"
            elif not twin:
                verdict = "no admissible route"
            else:
                verdict = "GO"
            best = min(twin, key=twin.get) if twin else None
            gain = ((e["fixed"] - twin[best]) / e["fixed"] * 100
                    if best and math.isfinite(e["fixed"]) else math.nan)
            cases.append({"case": cid, "mass_g": float(row.mass_g), "length_m": float(row.length_m),
                          "thrust_to_weight": float(row.thrust_to_weight), "verdict": verdict,
                          "delivery_s": e, "twin_choice": best,
                          "twin_choice_T_s": float(g.loc[best, "duration_s"]) if best else math.nan,
                          "twin_delivery_s": twin[best] if best else math.nan,
                          "fixed_T_s": float(g.loc["fixed", "duration_s"]),
                          "gain_vs_fixed_pct": gain,
                          "spread_pct": ((max(e[k] for k in DELIVERY_STRATEGIES)
                                          / min(e[k] for k in DELIVERY_STRATEGIES) - 1) * 100
                                         if verdict == "GO" else math.nan)})
        out[noise] = cases
    return out


def fig_trade_delivery(d: dict | None = None) -> dict:
    d = d or trade_delivery_data()
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [9 * 1.0 + 0.4, 3 * 1.25 + 0.4]})
    ymax = 5.0
    for ax, noise, keys, lab in ((axes[0], "assumed", DELIVERY_STRATEGIES, "(a)"),
                                 (axes[1], "half", ("fixed",) + DELIVERY_STRATEGIES, "(b)")):
        cases = d[noise]
        w = 0.82 / len(keys)
        for i, cs in enumerate(cases):
            if cs["verdict"] != "GO":
                txt = cs["verdict"].replace("no admissible route", "no admissible\nroute")
                ax.text(i, 0.12, txt, rotation=90, ha="center", va="bottom", fontsize=6.6,
                        color="#52514e")
                continue
            for j, k in enumerate(keys):
                x = i + (j - (len(keys) - 1) / 2) * w
                v = cs["delivery_s"][k]
                ax.bar(x, v, w * 0.9, color=STRATEGY[k][1], lw=0)
                if k == cs["twin_choice"]:
                    ax.plot(x, v + 0.13, marker="v", ms=3.6, color=COLORS["truth"])
                    ax.text(x, v + 0.27, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
            if math.isfinite(cs["gain_vs_fixed_pct"]):
                ax.text(i, ymax - 0.03, f"{_pct(-cs['gain_vs_fixed_pct'])}\nvs fixed",
                        ha="center", va="top", fontsize=6.6, linespacing=1.1)
        if noise == "assumed" and not any(math.isfinite(c["delivery_s"]["fixed"]) for c in cases):
            ax.text(1.5, ymax - 0.03, "no fixed duration is safe\nfor every GO payload",
                    ha="center", va="top", fontsize=6.6, color="#52514e", linespacing=1.1)
        ax.set_xticks(range(len(cases)),
                      [f"{c['mass_g']:g} g\n{c['length_m']:g} m" for c in cases], fontsize=7)
        ax.set_xlim(-0.55, len(cases) - 0.45)
        ax.set_ylim(0, ymax)
        ax.grid(axis="x", visible=False)
        panel_label(ax, lab)
    axes[0].set_ylabel("expected delivery time, 1 m (s)")
    axes[0].set_title("assumed sensor noise", loc="left", fontsize=8.5)
    axes[1].set_title("half position noise", loc="left", fontsize=8.5)
    fixed_T = d["half"][0]["fixed_T_s"]
    handles = [Patch(color=STRATEGY["fixed"][1], label=f"fixed {fixed_T:g} s (status quo)")]
    handles += [Patch(color=STRATEGY[k][1], label=STRATEGY[k][0]) for k in DELIVERY_STRATEGIES]
    handles += [Line2D([], [], marker="v", ms=3.6, ls="none", color=COLORS["truth"],
                       label="twin's choice")]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=6.8,
               handlelength=1.2, columnspacing=1.0)
    save(fig, "fig_trade_delivery")
    return {n: [{k: v for k, v in c.items()} for c in cs] for n, cs in d.items()}


# ============================================================================= B8 noise floor
def noise_floor_data(cid: str = case_id(6.5, 0.3), strategy: str = "unshaped") -> dict:
    out = {"case": cid, "strategy": strategy}
    c = candidates("assumed")
    g = c[(c.case == cid) & (c.strategy == strategy) & c.accel_ok].sort_values("duration_s")
    nom = g[g.nominal_peak_swing_deg.notna()]
    out["nominal"] = {"duration_s": nom.duration_s.to_numpy(),
                      "peak_deg": nom.nominal_peak_swing_deg.to_numpy()}
    for noise in ("assumed", "half"):
        cc = candidates(noise)
        gg = cc[(cc.case == cid) & (cc.strategy == strategy) & cc.evaluated]
        rows = {float(r.duration_s): {"p50": float(r.swing_p50_deg), "p95": float(r.swing_p95_deg),
                                      "p_exceed": float(r.p_exceed),
                                      "stopped_early": bool(r.stopped_early)}
                for _, r in gg.iterrows()}
        if strategy == "unshaped":  # the status quo's selection forecasts (no p50 stored)
            extra = _json((TS if noise == "assumed" else TS_HALF) / "extra_forecasts.json")
            for key, v in extra.items():
                case, T, kind = key.split("|")
                if case == cid and kind == "select" and float(T) not in rows:
                    rows[float(T)] = {"p50": math.nan, "p95": float(v["swing_p95_deg"]),
                                      "p_exceed": float(v["p_exceed"]),
                                      # early rejection stops after the 3rd exceedance of 40
                                      "stopped_early": float(v["p_exceed"]) > P_MAX + 1e-12}
        T = np.array(sorted(rows))
        out[noise] = {"duration_s": T,
                      "p50_deg": np.array([rows[t]["p50"] for t in T]),
                      "p95_deg": np.array([rows[t]["p95"] for t in T]),
                      "p_exceed": np.array([rows[t]["p_exceed"] for t in T]),
                      "stopped_early": np.array([rows[t]["stopped_early"] for t in T])}
    return out


def fig_noise_floor(d: dict | None = None) -> dict:
    d = d or noise_floor_data()
    fig, ax = plt.subplots(figsize=(HALF, 2.95), layout="constrained")
    n = d["nominal"]
    ax.plot(n["duration_s"], n["peak_deg"], color=COLORS["truth"], lw=1.2, marker="o", ms=2.8)
    styles = {"assumed": (COLORS["unshaped"], "assumed noise"),
              "half": (COLORS["teal"], "half position noise")}
    for noise, (col, name) in styles.items():
        r = d[noise]
        T, se = r["duration_s"], r["stopped_early"]
        for q, ls in (("p95", "-"), ("p50", "--")):
            y = r[f"{q}_deg"]
            ok = np.isfinite(y)
            if not ok.any():
                continue
            ax.plot(T[ok], y[ok], color=col, ls=ls, lw=1.1, zorder=3)
            if ok.sum() == 1:  # a lone point has no line style to tell what it is
                ax.annotate("median", (T[ok][0], y[ok][0]), xytext=(5, 0),
                            textcoords="offset points", fontsize=6.4, color=col, va="center")
            full, part = ok & ~se, ok & se
            ax.scatter(T[full], y[full], marker="o", s=12, color=col, zorder=4)
            ax.scatter(T[part], y[part], marker="o", s=12, facecolors="white", edgecolors=col,
                       lw=0.9, zorder=4)
    limit_line(ax, SWING_LIMIT_DEG)
    ax.text(4.08, SWING_LIMIT_DEG + 0.25, "15° limit", fontsize=6.6, color=COLORS["limit"],
            ha="right", va="bottom")
    # the gap the noise adds at the longest fully forecast move
    a = d["assumed"]
    ok = ~a["stopped_early"] & np.isfinite(a["p50_deg"])
    T_gap = float(a["duration_s"][ok].max())
    nom = float(n["peak_deg"][np.isclose(n["duration_s"], T_gap)][0])
    med = float(a["p50_deg"][np.isclose(a["duration_s"], T_gap)][0])
    ax.annotate("", (T_gap, med), (T_gap, nom),
                arrowprops=dict(arrowstyle="<->", color="#52514e", lw=0.8, shrinkA=1, shrinkB=1))
    ax.text(T_gap + 0.05, (nom + med) / 2, f"noise:\n+{med - nom:.1f}°\n(median)",
            fontsize=6.5, va="center", color="#333333")
    ax.set_xlim(1.9, 4.1)
    ax.set_ylim(0, 21)
    ax.set_xlabel("move time $T_m$ (s), plain 1 m move")
    ax.set_ylabel("peak swing (°)")
    k = COLORS["grey"]
    handles = [Line2D([], [], color=COLORS["truth"], marker="o", ms=2.8, lw=1.2,
                      label="noise-free"),
               Line2D([], [], color=k, lw=1.1, label="95 % with noise"),
               Line2D([], [], color=COLORS["unshaped"], lw=3, label="assumed noise"),
               Line2D([], [], color=k, lw=1.1, ls="--", label="median with noise"),
               Line2D([], [], color=COLORS["teal"], lw=3, label="half position noise"),
               Line2D([], [], marker="o", ls="none", ms=3.5, mfc="white", mec=k,
                      label="stopped early")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.4,
               handlelength=1.6, columnspacing=0.8)
    save(fig, "fig_noise_floor")
    full = ~a["stopped_early"]
    return {"gap_T_s": T_gap, "gap_nominal_deg": nom, "gap_median_deg": med,
            "nominal": dict(zip(n["duration_s"].tolist(), np.round(n["peak_deg"], 2).tolist())),
            "assumed_full": {float(t): (round(p50, 2), round(p95, 2)) for t, p50, p95 in
                             zip(a["duration_s"][full], a["p50_deg"][full], a["p95_deg"][full])},
            "half": {float(t): (round(p50, 2), round(p95, 2), bool(s)) for t, p50, p95, s in
                     zip(d["half"]["duration_s"], d["half"]["p50_deg"], d["half"]["p95_deg"],
                         d["half"]["stopped_early"])}}


# ============================================================================= B9 design residual
DESIGNS = (("zv_cl", "twin closed-loop mode"), ("zv_formula", "twin formula √(g(1+μ)/L)"),
           ("zv_ruler", "ruler √(g/L)"))


def design_residual_data(T: float = 2.0) -> dict:
    c = candidates("assumed")
    r = results("assumed")
    one = r[r.distance_m == 1.0].drop_duplicates("case")
    out = []
    for _, row in one.iterrows():
        vals = {}
        for k, _ in DESIGNS:
            g = c[(c.case == row.case) & (c.strategy == k) & np.isclose(c.duration_s, T)]
            vals[k] = float(g.iloc[0].nominal_residual_deg)
        out.append({"case": row.case, "mass_g": float(row.mass_g), "length_m": float(row.length_m),
                    "go_thrust": bool(row.thrust_to_weight >= N_MIN), "residual_deg": vals,
                    "cl_vs_ruler_pct": (vals["zv_cl"] / vals["zv_ruler"] - 1) * 100})
    return {"T_s": T, "cases": out}


def fig_design_residual(d: dict | None = None) -> dict:
    d = d or design_residual_data()
    cases = d["cases"]
    fig, ax = plt.subplots(figsize=(FULL, 2.3), layout="constrained")
    w = 0.8 / len(DESIGNS)
    color = {"zv_cl": STRATEGY["zv_cl"][1], "zv_formula": STRATEGY["zv_formula"][1],
             "zv_ruler": STRATEGY["zv_ruler"][1]}
    for j, (k, lab) in enumerate(DESIGNS):
        x = np.arange(len(cases)) + (j - (len(DESIGNS) - 1) / 2) * w
        ax.bar(x, [c["residual_deg"][k] for c in cases], w * 0.9, color=color[k], lw=0,
               label=f"ZV from the {lab}")
    top = max(max(c["residual_deg"].values()) for c in cases)
    for i, c in enumerate(cases):
        ax.text(i, max(c["residual_deg"].values()) + 0.06, _pct(c["cl_vs_ruler_pct"], 0),
                ha="center", va="bottom", fontsize=6.8)
    ax.text(-0.45, top * 1.2, "percentages: closed-loop design vs ruler", fontsize=6.6,
            color="#52514e", va="top")
    for x in (2.5, 5.5):  # payload-mass groups
        ax.axvline(x, color=COLORS["light"], lw=0.8)
    ax.set_xticks(range(len(cases)), [f"{c['mass_g']:g} g\n{c['length_m']:g} m"
                                      + ("" if c["go_thrust"] else "\n(thrust NO-GO)")
                                      for c in cases], fontsize=7)
    ax.set_xlim(-0.5, len(cases) - 0.5)
    ax.set_ylim(0, top * 1.22)
    ax.set_ylabel("residual swing (°)")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper center", fontsize=7, ncol=3)
    save(fig, "fig_design_residual")
    return {c["case"]: {**{k: round(v, 3) for k, v in c["residual_deg"].items()},
                        "cl_vs_ruler_pct": round(c["cl_vs_ruler_pct"], 1)} for c in cases}


# ============================================================================= main
FIGURES = {
    "fig_shaping_example": fig_shaping_example,
    "fig_surrogate_accuracy": fig_surrogate_accuracy,
    "fig_surrogate_pareto": fig_surrogate_pareto,
    "fig_decision_example": fig_decision_example,
    "fig_closed_loop_validation": fig_closed_loop_validation,
    "fig_trade_frontier": fig_trade_frontier,
    "fig_trade_delivery": fig_trade_delivery,
    "fig_noise_floor": fig_noise_floor,
    "fig_design_residual": fig_design_residual,
}


def _printable(x):
    if isinstance(x, dict):
        return {str(k): _printable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_printable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=None,
                    help="figure names to make (default: all)")
    ap.add_argument("--recompute", action="store_true",
                    help="re-fly the cached closed-loop runs of fig_closed_loop_validation")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    apply()
    for name in args.only or FIGURES:
        t0 = time.perf_counter()
        if name == "fig_closed_loop_validation":
            nums = fig_closed_loop_validation(
                closed_loop_data(closed_loop_cached(args.recompute, args.workers)))
        else:
            nums = FIGURES[name]()
        print(f"{name} ({time.perf_counter() - t0:.1f} s): "
              f"{json.dumps(_printable(nums), default=str)}", flush=True)
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
