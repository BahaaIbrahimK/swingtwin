"""Report figures and LaTeX tables of the fair machine-learning benchmark of the surrogate.

Every number is read from docs/surrogate/benchmark/ (written by experiments/surrogate_benchmark.py)
or from the fitted models in data/sim/surrogate/benchmark/; nothing is typed in.

    .venv/Scripts/python experiments/report_figures_ml.py
    .venv/Scripts/python experiments/report_figures_ml.py --only fig_ml_test

Figures (<Project>/report/figures/<name>.pdf + .png) and tables:
  fig_ml_search        validation RMSE of all 60 configurations of every family, per task, and
                       the one selected (selection on validation only)
  fig_ml_nn_search     what mattered in the neural-network search (validation RMSE relative to
                       the task's best network) and the training curves of a selected ensemble
  fig_ml_test          test RMSE with 95 % bootstrap intervals per family and task (+ NN seeds)
  fig_ml_bootstrap     paired-bootstrap RMSE difference: NN vs GP and vs the deployed GP
  fig_ml_calibration   calibration curves of the probabilistic models on the test set
  tab_ml_hyperparameters.tex, tab_ml_benchmark.tex
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # report_style

from report_style import COLORS, FULL, HALF, REPO, apply, panel_label, save  # noqa: E402
from report_style import OUT as OUT_FIG  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (report_style selected the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

from twin_core.surrogate import benchmark as bm  # noqa: E402

BENCH = Path(os.environ.get("SWINGTWIN_BENCH_OUT", REPO / "docs" / "surrogate" / "benchmark"))
CACHE = Path(os.environ.get("SWINGTWIN_BENCH_CACHE", REPO / "data" / "sim" / "surrogate" / "benchmark"))
SHAPERS = ("none", "zv", "zvd")
SHAPER_NAME = {"none": "plain", "zv": "ZV", "zvd": "ZVD", "pooled": "pooled"}
OUTPUT_NAME = {"peak": "peak swing", "delivery": "delivery time"}
UNIT = {"peak": "°", "delivery": "s"}
UNIT_TEX = {"peak": "$^\\circ$", "delivery": "s"}
FAMILIES = ("poly", "rbf", "hgb", "gp", "nn")
# palette validated with the dataviz checker (all pairs; CVD warning -> marker shapes differ too)
FAM = {
    "poly": ("polynomial", "#1f5fa8", "s"),
    "rbf": ("RBF", "#9d6fd0", "^"),
    "hgb": ("boosted trees", "#8a6d00", "D"),
    "gp": ("Gaussian process", "#006633", "o"),
    "nn": ("neural network", "#eb6834", "p"),
    "deployed_gp": ("deployed GP", COLORS["grey"], "o"),
}
SHORT = {"poly": "poly.", "rbf": "RBF", "hgb": "trees", "gp": "GP", "nn": "NN"}
BOOT_SEED, N_BOOT = 541, 4000


def nice_log_ticks(ax, axis="y", max_ticks=6):
    """Readable ticks on a log axis: plain numbers from 1-1.2-1.5-2-3-5-7 x 10^k inside the limits."""
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    cands = sorted({round(m * 10.0**k, 12) for k in range(-4, 7)
                    for m in (1, 1.2, 1.5, 2, 3, 5, 7)})
    ticks = [c for c in cands if lo <= c <= hi]
    for step_set in ((1, 1.2, 1.5, 2, 3, 5, 7), (1, 1.5, 2, 3, 5, 7), (1, 2, 3, 5), (1, 2, 5),
                     (1, 3), (1,)):
        t = [c for c in ticks if any(abs(c / 10.0**np.floor(np.log10(c)) - m) < 1e-9
                                     for m in step_set)]
        if len(t) <= max_ticks and len(t) >= 2:
            ticks = t
            break
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


def _read(name):
    return pd.read_csv(BENCH / name)


def chosen() -> dict:
    return json.loads((BENCH / "chosen_configs.json").read_text())


def search_logs() -> pd.DataFrame:
    return pd.concat([_read(f"search_log_{f}.csv") for f in FAMILIES
                      if (BENCH / f"search_log_{f}.csv").exists()], ignore_index=True)


# ============================================================================= search figure
def search_data() -> dict:
    log = search_logs()
    ch = chosen()
    return {"log": log[["family", "shaper", "output", "config_id", "val_rmse", "status"]],
            "chosen": {k: (v["chosen_id"], v["val_rmse"]) for k, v in ch.items()}}


def fig_ml_search(d: dict | None = None) -> dict:
    d = d or search_data()
    log, ch = d["log"], d["chosen"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.1), sharex=True)
    rng = np.random.default_rng(0)
    out = {}
    for i, output in enumerate(bm.OUTPUTS):
        for j, shaper in enumerate(SHAPERS):
            ax = axes[i, j]
            g = log[(log.shaper == shaper) & (log.output == output)]
            ok = g[np.isfinite(g.val_rmse) & (g.status == "ok")]
            best = ok.val_rmse.min()
            top = min(12 * best, 1.05 * ok.val_rmse.max())
            for k, f in enumerate(FAMILIES):
                h = ok[ok.family == f]
                if h.empty:
                    continue
                name, c, mk = FAM[f]
                x = k + rng.uniform(-0.28, 0.28, len(h))
                y = np.minimum(h.val_rmse.to_numpy(), top)
                clipped = h.val_rmse.to_numpy() > top
                ax.scatter(x[~clipped], y[~clipped], s=7, color=c, alpha=0.35, lw=0, marker=mk)
                ax.scatter(x[clipped], y[clipped], s=18, color=c, alpha=0.6, lw=0,
                           marker="$\\uparrow$")
                cid, v = ch[f"{f}/{shaper}/{output}"]
                ax.scatter([k], [v], s=46, color=c, marker=mk, edgecolors="black", lw=0.8, zorder=5)
                nf = int((g.family == f).sum() - len(h))
                if nf:
                    ax.text(k, top * 1.02, f"{nf}✗", ha="center", va="bottom", fontsize=6,
                            color=COLORS["grey"])
                out[f"{f}/{shaper}/{output}"] = {"chosen_val_rmse": round(v, 4),
                                                 "best_val_rmse": round(float(h.val_rmse.min()), 4),
                                                 "failed": nf}
            ax.set_yscale("log")
            ax.set_ylim(best * 0.8, top * 1.3)
            nice_log_ticks(ax)
            ax.set_xticks(range(len(FAMILIES)))
            ax.set_xticklabels([SHORT[f] for f in FAMILIES], fontsize=7)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel(f"validation RMSE ({UNIT[output]})\n{OUTPUT_NAME[output]}")
            if i == 0:
                ax.set_title(SHAPER_NAME[shaper])
    handles = [Line2D([], [], ls="", marker="o", color="#777777", alpha=0.4, ms=4,
                      label="one configuration (60 per family)"),
               Line2D([], [], ls="", marker="o", color="#777777", mec="black", ms=6.5,
                      label="selected (validation RMSE, 1-SE rule)"),
               Line2D([], [], ls="", marker="$\\uparrow$", color="#777777", ms=6,
                      label="above 12$\\times$ the best (drawn at the top)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_ml_search")
    return out


# ============================================================================= NN search figure
NN_FACTORS = (("optimizer", "optimiser", {"adam": "Adam", "adamw": "AdamW", "lbfgs": "L-BFGS"}),
              ("head", "head / loss", {"mse": "MSE", "nll": "NLL", "beta_nll": "$\\beta$-NLL"}),
              ("refit_full", "refit on all\ntraining rows", {False: "no", True: "yes"}),
              ("activation", "activation", {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU",
                                            "tanh": "tanh"}))


def nn_search_data() -> dict:
    log = _read("search_log_nn.csv")
    log = log[(log.status == "ok") & np.isfinite(log.val_rmse)].copy()
    log["rel"] = log.val_rmse / log.groupby(["shaper", "output"]).val_rmse.transform("min")
    for k in ("p_refit_full", "p_residual", "p_layernorm", "p_log_target"):
        log[k] = log[k].astype(str).str.lower().map({"true": True, "false": False})
    curves = None
    p = CACHE / "models" / "nn_zv_peak_seed0.pkl"
    if p.exists():
        m = pickle.loads(p.read_bytes())["model"]
        curves = {"history": m.history, "optimizer": m.config.optimizer, "head": m.config.head,
                  "phase2": m.train_info.get("phase2"), "phase1": m.train_info["phase1"]}
    summary = {}
    for key, _, labels in NN_FACTORS:
        g = log.groupby(f"p_{key}").rel
        summary[key] = {str(labels.get(v, v)): {"median": round(float(s.median()), 3),
                                                "best": round(float(s.min()), 3), "n": int(len(s))}
                        for v, s in g}
    return {"log": log, "curves": curves, "summary": summary}


def fig_ml_nn_search(d: dict | None = None) -> dict:
    d = d or nn_search_data()
    log = d["log"]
    fig = plt.figure(figsize=(FULL, 4.3))
    gs = fig.add_gridspec(2, 4, height_ratios=(1, 1), hspace=0.55, wspace=0.45)
    ax0 = fig.add_subplot(gs[0, :2])
    opt_style = {"adam": ("#1f5fa8", "o"), "adamw": ("#9d6fd0", "s"), "lbfgs": ("#eb6834", "D")}
    for opt, (c, mk) in opt_style.items():
        h = log[log.p_optimizer == opt]
        ax0.scatter(h.n_params, h.rel, s=9, color=c, marker=mk, alpha=0.6, lw=0,
                    label={"adam": "Adam", "adamw": "AdamW", "lbfgs": "L-BFGS"}[opt])
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    nice_log_ticks(ax0)
    ax0.set_xlabel("parameters per member")
    ax0.set_ylabel("validation RMSE /\nbest network of the task")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5,
               handletextpad=0.1, columnspacing=0.8)
    panel_label(ax0, "(a)", y=1.08)
    ax1 = fig.add_subplot(gs[0, 2:])
    c = d["curves"]
    if c is not None:
        h = c["history"]
        if c["optimizer"] == "lbfgs":  # rows: member, iteration, train loss, inner-split loss
            for m in np.unique(h[:, 0]):
                hm = h[h[:, 0] == m]
                ax1.plot(hm[:, 1], hm[:, 3], lw=0.9, color=COLORS["grey"], alpha=0.9)
                ax1.plot(hm[:, 1], hm[:, 2], lw=0.9, color=FAM["nn"][1], alpha=0.8)
        else:  # rows: step, mean train loss, inner-split loss of every member
            ax1.plot(h[:, 0], h[:, 1], lw=0.9, color=FAM["nn"][1])
            for k in range(2, h.shape[1]):
                ax1.plot(h[:, 0], h[:, k], lw=0.8, color=COLORS["grey"], alpha=0.9)
        for b in c["phase1"]["best_step"]:
            ax1.axvline(b, color=COLORS["light"], lw=0.7, zorder=0)
        if c.get("phase2"):
            ax1.axvline(c["phase2"]["steps"], color="black", ls="--", lw=0.8)
            ax1.text(c["phase2"]["steps"], 0.97, " refit length", transform=ax1.get_xaxis_transform(),
                     fontsize=6.5, va="top")
        vals = h[:, 2:]
        if np.all(vals[np.isfinite(vals)] > 0):
            ax1.set_yscale("log")
        ax1.set_xlabel("L-BFGS iteration" if c["optimizer"] == "lbfgs" else "optimiser step")
        ax1.set_ylabel("MSE (standardised)" if c.get("head") == "mse"
                       else "Gaussian NLL (standardised)")
        ax1.legend(handles=[Line2D([], [], color=FAM["nn"][1], lw=1, label="training loss"),
                            Line2D([], [], color=COLORS["grey"], lw=1,
                                   label="inner-split loss (early stopping)")],
                   loc="upper right", fontsize=6.5)
        ax1.text(0.02, 1.03, "selected ensemble, ZV peak swing (5 members)",
                 transform=ax1.transAxes, fontsize=7.5, va="bottom")
    panel_label(ax1, "(b)")
    for k, (key, title, labels) in enumerate(NN_FACTORS):
        ax = fig.add_subplot(gs[1, k])
        levels = [v for v in labels if (log[f"p_{key}"] == v).any()]
        for i, v in enumerate(levels):
            r = log.loc[log[f"p_{key}"] == v, "rel"].to_numpy()
            x = i + np.random.default_rng(i).uniform(-0.25, 0.25, len(r))
            ax.scatter(x, r, s=5, color=COLORS["grey"], alpha=0.45, lw=0)
            ax.plot([i - 0.32, i + 0.32], [np.median(r)] * 2, color="black", lw=1.2)
            ax.scatter([i], [r.min()], s=22, color=FAM["nn"][1], marker="*", zorder=5, lw=0)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([labels[v] for v in levels], fontsize=6.5, rotation=30, ha="right",
                           rotation_mode="anchor")
        ax.set_yscale("log")
        nice_log_ticks(ax)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=7.5)
        if k == 0:
            ax.set_ylabel("validation RMSE /\nbest network")
        panel_label(ax, f"({'cdef'[k]})")
    fig.legend(handles=[Line2D([], [], color="black", lw=1.2, label="median"),
                        Line2D([], [], ls="", marker="*", color=FAM["nn"][1], ms=6,
                               label="best configuration")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    save(fig, "fig_ml_nn_search")
    return d["summary"]


# ============================================================================= test figure
def _boot_rmse_ci(y, mu, n_boot=N_BOOT, seed=BOOT_SEED):
    idx = bm.bootstrap_indices(len(y), n_boot, seed)
    r = np.sqrt(np.mean((np.asarray(mu) - np.asarray(y))[idx] ** 2, axis=1))
    return np.quantile(r, [0.025, 0.975])


def test_data() -> dict:
    pred = _read("test_predictions.csv")
    rows = []
    for (f, o), g in pred.groupby(["family", "output"]):
        if f == "mean":
            continue
        for s in SHAPERS + ("pooled",):
            h = g if s == "pooled" else g[g.shaper == s]
            h = h.sort_values(["shaper", "case_id"])
            if s == "pooled":
                idx = bm.bootstrap_indices(len(h), N_BOOT, BOOT_SEED, h.shaper.to_numpy())
                r = np.sqrt(np.mean((h.mu.to_numpy() - h.y.to_numpy())[idx] ** 2, axis=1))
                lo, hi = np.quantile(r, [0.025, 0.975])
            else:
                lo, hi = _boot_rmse_ci(h.y.to_numpy(), h.mu.to_numpy())
            rows.append({"family": f, "output": o, "shaper": s,
                         "rmse": float(np.sqrt(np.mean((h.mu - h.y) ** 2))), "lo": lo, "hi": hi})
    seeds = _read("nn_seeds.csv") if (BENCH / "nn_seeds.csv").exists() else None
    seed_rows = []
    if seeds is not None:
        t = seeds[seeds.split == "test"]
        for (o, s), g in t.groupby(["output", "shaper"]):
            seed_rows += [{"output": o, "shaper": s, "seed": int(r.seed), "rmse": r.rmse}
                          for r in g.itertuples()]
    return {"table": pd.DataFrame(rows), "seeds": pd.DataFrame(seed_rows)}


def fig_ml_test(d: dict | None = None) -> dict:
    d = d or test_data()
    t, seeds = d["table"], d["seeds"]
    order = FAMILIES + ("deployed_gp",)
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7))
    xs = {s: i for i, s in enumerate(SHAPERS + ("pooled",))}
    off = np.linspace(-0.32, 0.32, len(order))
    out = {}
    for ax, output in zip(axes, bm.OUTPUTS):
        for k, f in enumerate(order):
            h = t[(t.family == f) & (t.output == output)]
            if h.empty:
                continue
            name, c, mk = FAM[f]
            x = np.array([xs[s] for s in h.shaper]) + off[k]
            ax.errorbar(x, h.rmse, yerr=[h.rmse - h.lo, h.hi - h.rmse], fmt="none", ecolor=c,
                        elinewidth=0.9, capsize=0)
            ax.scatter(x, h.rmse, s=20, marker=mk, color="white" if f == "deployed_gp" else c,
                       edgecolors=c, lw=1.0, zorder=4, label=name)
            out[f"{f}/{output}"] = {s: round(v, 4) for s, v in zip(h.shaper, h.rmse)}
        if not seeds.empty:
            k = order.index("nn")
            for s in SHAPERS:
                v = seeds[(seeds.output == output) & (seeds.shaper == s)].rmse
                ax.scatter(np.full(len(v), xs[s] + off[k] + 0.07), v, s=4, color="black", lw=0,
                           zorder=5)
        ax.set_yscale("log")
        nice_log_ticks(ax)
        ax.set_xticks(list(xs.values()))
        ax.set_xticklabels([SHAPER_NAME[s] for s in xs])
        ax.axvline(2.5, color=COLORS["light"], lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(f"test RMSE, {OUTPUT_NAME[output]} ({UNIT[output]})")
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], ls="", marker="o", color="black", ms=2.5))
    lab.append("NN, 5 training seeds")
    fig.legend(h, lab, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.06), fontsize=6.8,
               handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_ml_test")
    return out


# ============================================================================= bootstrap figure
def bootstrap_data() -> pd.DataFrame:
    b = _read("bootstrap.csv")
    return b[(b.nn_seed == 0) & (b.a == "nn")]


def fig_ml_bootstrap(d: pd.DataFrame | None = None) -> dict:
    d = bootstrap_data() if d is None else d
    fig, ax = plt.subplots(figsize=(HALF * 1.25, 2.9))
    rows = [(o, s) for o in bm.OUTPUTS for s in SHAPERS + ("pooled",)]
    y = np.arange(len(rows))[::-1]
    style = {"gp": (FAM["gp"][1], "o", "NN $-$ GP (this benchmark)", 0.13),
             "deployed_gp": (FAM["deployed_gp"][1], "s", "NN $-$ deployed GP", -0.13)}
    out = {}
    for b, (c, mk, lab, dy) in style.items():
        h = d[d.b == b].set_index(["output", "shaper"])
        vals = [h.loc[r] if r in h.index else None for r in rows]
        for yy, v in zip(y, vals):
            if v is None:
                continue
            rel = 100 * np.array([v["diff"], v.ci_lo, v.ci_hi]) / v.rmse_b
            ax.plot(rel[1:], [yy + dy] * 2, color=c, lw=1.2)
            ax.scatter([rel[0]], [yy + dy], color=c, marker=mk, s=16, zorder=4,
                       label=lab if yy == y[0] else None)
        out[b] = {f"{o}/{s}": [round(float(h.loc[(o, s)]["diff"]), 4),
                               round(float(h.loc[(o, s)].ci_lo), 4),
                               round(float(h.loc[(o, s)].ci_hi), 4)]
                  for o, s in rows if (o, s) in h.index}
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{OUTPUT_NAME[o].split()[0]}, {SHAPER_NAME[s]}" for o, s in rows],
                       fontsize=7)
    ax.axhline(3.5, color=COLORS["light"], lw=0.8)
    ax.set_xlabel("test RMSE difference, % of the GP's RMSE\n(95 % paired bootstrap interval)")
    ax.grid(axis="y", visible=False)
    ax.text(0.02, 1.01, "NN better", transform=ax.transAxes, fontsize=6.5, ha="left", va="bottom")
    ax.text(0.98, 1.01, "GP better", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), fontsize=6.5, ncol=1)
    save(fig, "fig_ml_bootstrap")
    return out


# ============================================================================= calibration figure
def calibration_data() -> pd.DataFrame:
    c = _read("calibration_curves.csv")
    return c[(c.shaper == "pooled") & c.family.isin(["gp", "nn", "deployed_gp"])]


def fig_ml_calibration(d: pd.DataFrame | None = None) -> dict:
    d = calibration_data() if d is None else d
    m = _read("test_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL * 0.72, 2.45))
    out = {}
    for ax, output in zip(axes, bm.OUTPUTS):
        ax.plot([0, 1], [0, 1], color=COLORS["grey"], ls=":", lw=1.0)
        for f, ls in (("deployed_gp", "--"), ("gp", "-"), ("nn", "-")):
            h = d[(d.family == f) & (d.output == output)]
            if h.empty:
                continue
            r = m[(m.family == f) & (m.output == output) & (m.shaper == "pooled")].iloc[0]
            ax.plot(h.nominal, h.observed, color=FAM[f][1], ls=ls, lw=1.2,
                    label=f"{ {'deployed_gp': 'deployed GP', 'gp': 'GP', 'nn': 'NN'}[f]} {r.crps:.3f}")
            out[f"{f}/{output}"] = {"cal_err": round(float(r.cal_err), 4),
                                    "cov2": round(float(r.cov2), 3), "crps": round(float(r.crps), 4)}
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("nominal coverage")
        ax.set_title(f"{OUTPUT_NAME[output]} ({UNIT[output]}), pooled", fontsize=8)
        ax.legend(loc="lower right", fontsize=6, handlelength=1.6, title="CRPS",
                  title_fontsize=6)
    axes[0].set_ylabel("observed fraction inside")
    fig.tight_layout()
    save(fig, "fig_ml_calibration")
    return out


# ============================================================================= tables
def _tex(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


def _fmt_val(key, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if key in ("alpha", "smoothing", "weight_decay", "lr", "learning_rate",
                   "l2_regularization"):
            if v == 0:
                return "0"
            mant, exp = f"{v:.0e}".split("e")  # one significant digit
            exp = int(exp)
            if -2 <= exp <= 3:  # 0.03 ... 1000 read best as decimals
                return f"{float(mant) * 10.0 ** exp:g}"
            return f"$10^{{{exp}}}$" if mant == "1" else f"${mant}\\cdot10^{{{exp}}}$"
        return f"{v:g}"
    if key == "batch_size" and v == 0:
        return "full"
    return {"thin_plate_spline": "TPS", "matern12": "M$_{1/2}$", "matern32": "M$_{3/2}$",
            "matern52": "M$_{5/2}$", "rbf": "SE", "rq": "RQ", "two_scale": "2-scale",
            "identity": "id", "beta_nll": "$\\beta$-NLL", "nll": "NLL", "mse": "MSE",
            "lbfgs": "L-BFGS", "adamw": "AdamW", "adam": "Adam", "multiquadric": "MQ",
            "gaussian": "Gauss", "xavier": "Glorot", "torch": "default", "silu": "SiLU",
            "gelu": "GELU", "relu": "ReLU"}.get(v, _tex(v))


SPACE_TEX = {
    "poly": [("degree", "total degree", "1--6", "covers the CV optimum (3--4) of the earlier study and the under-determined end"),
             ("alpha", "ridge $\\alpha$", "0 (min-norm LS), $10^{-6}$--$10^{3}$ (10 values)", "standardised monomials; $\\alpha$ trades the variance of high degrees")],
    "rbf": [("kernel", "kernel", "TPS, cubic, quintic; MQ, Gauss", "polyharmonic (scale-free) and shape-parameter kernels"),
            ("epsilon", "shape $\\varepsilon$", "0.2, 0.5, 1 (MQ, Gauss)", "nearest-neighbour spacing $\\approx$1 in standardised inputs"),
            ("smoothing", "smoothing", "0--10 (10 values; 5 for MQ/Gauss)", "the targets have steps and kinks: exact interpolation may overfit")],
    "gp": [("kernel", "kernel", "Mat\\'ern M$_{1/2}$, M$_{3/2}$, M$_{5/2}$; SE; RQ", "from rough to infinitely smooth responses"),
           ("ard", "length scales", "isotropic, ARD", "ARD lets irrelevant inputs drop out"),
           ("structure", "structure", "single; + linear trend; + 2nd scale", "trend for extrapolation; short scale for kinks"),
           ("target", "target", "identity, log", "both outputs are positive and skewed")],
    "nn": [("depth", "hidden layers", "1--4", "small data: shallow to moderately deep"),
           ("width", "width", "16, 32, 64, 128, 256", "from under- to heavily over-parameterised"),
           ("activation", "activation", "ReLU, GELU, SiLU, tanh", "smooth activations suit smooth responses"),
           ("residual", "residual", "no, yes (pre-norm)", "eases optimisation of deeper nets"),
           ("layernorm", "LayerNorm", "no, yes", "conditioning of hidden activations"),
           ("head", "head / loss", "MSE; Gaussian NLL; $\\beta$-NLL ($\\beta$=0.5)", "mean only vs.\\ mean + variance"),
           ("optimizer", "optimiser", "Adam, AdamW, L-BFGS (full batch)", "first-order mini-batch vs.\\ quasi-Newton"),
           ("lr", "learning rate", "$3\\cdot10^{-4}$--$3\\cdot10^{-2}$ (log)", "Adam/AdamW only; cosine decay"),
           ("weight_decay", "weight decay", "$10^{-7}$--$10^{-2}$ (log)", "the main regulariser"),
           ("batch_size", "batch size", "32, 64, 128, full", "Adam/AdamW only"),
           ("budget", "max.\\ steps", "Adam 3k/6k/12k; L-BFGS 1k/2k/4k", "early stopping on an inner split of TRAIN"),
           ("refit_full", "refit on all rows", "no, yes", "early-stopped length, then all training rows"),
           ("log_target", "log target", "no, yes", "as for the GP"),
           ("init", "initialisation", "PyTorch default, Glorot", "matters for L-BFGS-trained tanh nets")],
    "hgb": [("learning_rate", "learning rate", "0.01--0.3 (log)", "shrinkage"),
            ("max_iter", "trees", "200, 500, 1000, 2000", "boosting rounds"),
            ("max_leaf_nodes", "leaves per tree", "7, 15, 31, 63", "interaction order"),
            ("min_samples_leaf", "min.\\ leaf size", "2, 5, 10, 20", "variance control"),
            ("l2_regularization", "L2", "$10^{-4}$--10 (log)", "leaf-value shrinkage"),
            ("max_features", "feature fraction", "0.5, 0.75, 1", "decorrelates trees"),
            ("log_target", "log target", "no, yes", "as for the GP")],
}
SHORT_TEX = {"poly": "Polynomial (ridge)", "rbf": "RBF interpolation", "gp": "Gaussian process",
             "nn": "Neural network (deep ensemble)", "hgb": "Gradient-boosted trees"}
FAMILY_TEX = {"poly": "Polynomial (ridge)", "rbf": "RBF interpolation", "gp": "Gaussian process",
              "nn": "Neural network (deep ensemble, 5 members)", "hgb": "Gradient-boosted trees"}


def _chosen_values(ch, family, key) -> dict:
    """{'peak': 'a / b / c', 'delivery': 'd / e / f'}: the chosen value per shaper
    (plain / ZV / ZVD), with a line-break opportunity after each slash."""
    out = {}
    for output in ("peak", "delivery"):
        vals = []
        for s in SHAPERS:
            p = ch[f"{family}/{s}/{output}"]["params"]
            v = p.get(key)
            if family == "nn" and key == "budget":
                v = bm.NN_STEPS[p["optimizer"]][int(v)]
            if family == "nn" and p.get("optimizer") == "lbfgs" and key in ("lr", "batch_size"):
                v = None
            if family == "gp" and key == "ard":
                v = "ARD" if v else "iso."
            vals.append(_fmt_val(key, v))
        out[output] = " /\\allowbreak\\ ".join(vals)
    return out


HYPER_FAMILIES = {"classic": ("poly", "rbf", "gp", "hgb"), "nn": ("nn",)}


def n_simpler(ch, family) -> int:
    """Tasks in which the one-standard-error rule chose a simpler model than the validation-best."""
    keys = [f"{family}/{sh}/{o}" for o in bm.OUTPUTS for sh in SHAPERS]
    return sum(ch[k]["chosen_id"] != ch[k]["best_id"] for k in keys)


def write_hyperparameter_table(path: Path | None = None, part: str = "classic") -> Path:
    """One table per part ('classic': polynomial, RBF, GP, trees; 'nn': the network): the search
    space, the chosen value for the peak swing and for the delivery time (plain / ZV / ZVD each),
    and the reason for the range. Ragged-right cells, so nothing is stretched or hyphenated."""
    ch = chosen()
    name = "tab_ml_hyperparameters" + ("" if part == "classic" else "_nn") + ".tex"
    path = Path(path or (OUT_FIG / name))
    rr = ">{\\raggedright\\arraybackslash}"
    lines = ["% generated by experiments/report_figures_ml.py from "
             "docs/surrogate/benchmark/chosen_configs.json -- do not edit",
             f"\\begin{{tabularx}}{{\\linewidth}}{{@{{}}{rr}p{{2.45cm}}{rr}p{{3.05cm}}"
             f"{rr}p{{2.45cm}}{rr}p{{2.45cm}}{rr}X@{{}}}}", "\\toprule",
             "Hyper-parameter & Search space & \\multicolumn{2}{c}{Chosen value (plain / ZV / ZVD)}"
             " & Why this range \\\\", "\\cmidrule(lr){3-4}",
             " & & peak swing & delivery time & \\\\"]
    for family in HYPER_FAMILIES[part]:
        # family heading: one unbreakable line, so the short name
        lines += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{SHORT_TEX[family]}}}"
                               f" \\quad 60 configurations per task; the 1-SE rule chose a "
                               f"simpler one in {n_simpler(ch, family)} of 6}} \\\\",
                  "\\addlinespace[1pt]"]
        for key, label, space, why in SPACE_TEX[family]:
            v = _chosen_values(ch, family, key)
            lines.append(f"{label} & {space} & {v['peak']} & {v['delivery']} & {why} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_benchmark_table(path: Path | None = None) -> Path:
    t = _read("test_metrics.csv")
    timing = _read("timing.csv").set_index("family") if (BENCH / "timing.csv").exists() else None
    path = Path(path or (OUT_FIG / "tab_ml_benchmark.tex"))
    order = ("mean",) + FAMILIES + ("deployed_gp",)
    names = {**{f: FAM[f][0] for f in FAM}, "mean": "mean baseline", "nn": "neural network",
             "deployed_gp": "deployed GP"}
    lines = ["% generated by experiments/report_figures_ml.py from "
             "docs/surrogate/benchmark/test_metrics.csv -- do not edit",
             "% RMSE per shaper; the other columns pooled over the 420 test flights of an output; "
             "the best of the five families in bold (deployed GP for reference)",
             "\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{RMSE} & \\multicolumn{9}{c}{pooled} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(l){5-13}",
             "Model & plain & ZV & ZVD & bias & RMSE & MAE & MaxAE & $R^2$ & CRPS & "
             "$\\pm1\\sigma$ & $\\pm2\\sigma$ & $\\rho_s$ \\\\"]
    for output in bm.OUTPUTS:
        sub = t[t.output == output]
        lines += ["\\midrule", f"\\multicolumn{{13}}{{@{{}}l}}{{\\textbf{{{OUTPUT_NAME[output].capitalize()}"
                               f" ({UNIT_TEX[output]})}}}} \\\\"]
        fam = sub[sub.family.isin(FAMILIES)]
        best = {}
        for s in SHAPERS + ("pooled",):
            g = fam[fam.shaper == s].set_index("family")
            best[s] = {c: (g[c].abs().idxmin() if c == "bias" else g[c].idxmax() if c == "r2"
                           else g[c].idxmin()) for c in ("rmse", "mae", "maxae", "r2", "crps", "bias")}
        for f in order:
            g = sub[sub.family == f].set_index("shaper")
            if g.empty:
                continue

            def cell(s, c, fmt):
                v = g.loc[s, c]
                if v is None or not np.isfinite(v):
                    return "--"
                txt = format(v, fmt)
                return f"\\textbf{{{txt}}}" if f in FAMILIES and best[s].get(c) == f else txt

            p = "pooled"
            cov = (lambda c: "--" if f == "mean" or not np.isfinite(g.loc[p, c])
                   else f"{100 * g.loc[p, c]:.0f}\\,\\%")
            rho = "--" if f == "mean" or not np.isfinite(g.loc[p, "spearman"]) else f"{g.loc[p, 'spearman']:.2f}"
            crps = "--" if f == "mean" else cell(p, "crps", ".3f")
            lines.append(f"{names[f]} & " + " & ".join(cell(s, "rmse", ".3f") for s in SHAPERS)
                         + f" & {g.loc[p, 'bias']:+.3f} & {cell(p, 'rmse', '.3f')} & "
                         f"{cell(p, 'mae', '.3f')} & {cell(p, 'maxae', '.2f')} & "
                         f"{cell(p, 'r2', '.4f')} & {crps} & {cov('cov1')} & {cov('cov2')} & {rho} \\\\")
    if timing is not None:
        times = [f"{names[f]} {timing.loc[f, 'decision_s']:.3f}\\,s" for f in
                 FAMILIES + ("deployed_gp",) if f in timing.index]
        half = (len(times) + 1) // 2  # two short lines: an l column does not wrap
        lines += ["\\midrule", "\\multicolumn{13}{@{}l}{\\textbf{Time of one decision (27 routes "
                  "$\\times$ 200 samples, one core)}} \\\\",
                  " & \\multicolumn{12}{l}{" + ", ".join(times[:half]) + ",} \\\\",
                  " & \\multicolumn{12}{l}{" + ", ".join(times[half:]) + "} \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def tables() -> dict:
    return {"hyperparameters": str(write_hyperparameter_table(part="classic")),
            "hyperparameters_nn": str(write_hyperparameter_table(part="nn")),
            "benchmark": str(write_benchmark_table())}


FIGURES = {"fig_ml_search": fig_ml_search, "fig_ml_nn_search": fig_ml_nn_search,
           "fig_ml_test": fig_ml_test, "fig_ml_bootstrap": fig_ml_bootstrap,
           "fig_ml_calibration": fig_ml_calibration, "tables": tables}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=None)
    args = ap.parse_args()
    apply()
    for name in args.only or FIGURES:
        print(name, json.dumps(FIGURES[name](), default=float, indent=1)[:3000])


if __name__ == "__main__":
    main()
