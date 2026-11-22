"""Final-report figures that explain the machine-learning surrogate: how its training data were
sampled, how its error falls with more data, what the Gaussian processes learned, and why the
decision uses the sample sizes it does.

Every number is read from stored results or recomputed with the project's own code
(``twin_core.surrogate``); nothing is typed in. ``*_data`` functions return the numbers
(``tests/test_report_figures_surrogate.py`` checks them); ``fig_*`` functions draw them in the
report style to ``<Project>/report/figures/<name>.pdf`` and ``.png``.

    .venv/Scripts/python experiments/report_figures_surrogate.py
    .venv/Scripts/python experiments/report_figures_surrogate.py --only fig_surrogate_learning

Figures and sources:
  fig_surrogate_doe       maximin Latin hypercube vs plain LHS vs random sampling (phi_min of 300
                          designs each, recomputed with twin_core.surrogate.doe) and the ZV design
                          actually flown, with its held-out test points (data/sim/surrogate/design.parquet)
  fig_surrogate_learning  test RMSE against the number of training flights, per shaper, output and
                          model family (docs/surrogate/results/learning_curves.csv, 3 random
                          subsets per size; mean baseline from model_comparison.csv)
  fig_surrogate_ard       the deployed GPs' ARD length scales (data/sim/surrogate/forecaster.pkl)
  fig_sampling_oc         probability that a route passes the decision's sample tests as a function
                          of its true exceedance probability (binomial; 40-sample selection,
                          100-sample confirmation)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))  # report_style

from report_style import COLORS, FULL, HALF, REPO, apply, panel_label, save  # noqa: E402
from report_style import OUT as OUT_FIG  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (report_style selected the Agg backend)

from twin_core.decision.decide import CONFIDENCE  # noqa: E402
from twin_core.surrogate.doe import lhs_design, maximin_lhs, min_pairwise_distance, random_design  # noqa: E402
from twin_core.surrogate.domain import bounds, input_names  # noqa: E402

SUR = REPO / "data" / "sim" / "surrogate"
RES = REPO / "docs" / "surrogate" / "results"
SHAPERS = ("none", "zv", "zvd")
SHAPER_NAME = {"none": "plain", "zv": "ZV", "zvd": "ZVD"}
FAMILY = {"poly": ("polynomial", COLORS["grey"], "s"), "rbf": ("cubic RBF", COLORS["truth"], "^"),
          "mlp": ("MLP (2$\\times$32 tanh)", COLORS["teal"], "D"), "gp": ("Gaussian process", COLORS["green"], "o")}
INPUT_LABEL = {"mass_kg": "$m_p$", "length_m": "$L_{\\mathrm{eff}}$", "damping_per_s": "$b$", "distance_m": "$D$",
               "move_time_s": "$T_m$", "freq_ratio": "$r_d$", "design_zeta": "$\\zeta_d$"}
P_MAX = 1.0 - CONFIDENCE  # 0.05
N_SELECT, N_CONFIRM = 40, 100  # decide(): selection and independent confirmation sample sizes


# ============================================================================= sampling (DoE)
def unit_design(shaper: str, split: str | None = None) -> np.ndarray:
    """The flown design of a shaper, mapped back to the unit cube (train + test unless split)."""
    d = pd.read_parquet(SUR / "design.parquet")
    d = d[d.shaper == shaper]
    if split is not None:
        d = d[d.split == split]
    lo, hi = bounds(shaper)
    X = d[list(input_names(shaper))].to_numpy(float)
    return (X - lo) / (hi - lo)


def doe_data(n_draws: int = 300, seed: int = 7) -> dict:
    """phi_min of random, LHS and maximin-LHS designs of the sizes flown, and of the flown designs."""
    out = {}
    rng = np.random.default_rng(seed)
    for shaper in ("none", "zv"):
        U = unit_design(shaper)
        n, dim = U.shape
        rand = np.array([min_pairwise_distance(random_design(n, dim, rng)) for _ in range(n_draws)])
        lhs = np.array([min_pairwise_distance(lhs_design(n, dim, rng)) for _ in range(n_draws)])
        out[shaper] = {"n": n, "d": dim, "random": rand, "lhs": lhs,
                       "used": float(min_pairwise_distance(U)),
                       "random_median": float(np.median(rand)), "lhs_median": float(np.median(lhs))}
    out["zv_train"] = unit_design("zv", "train")
    out["zv_test"] = unit_design("zv", "test")
    out["zv_names"] = list(input_names("zv"))
    return out


def fig_surrogate_doe(d: dict | None = None) -> dict:
    d = d or doe_data()
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, shaper, lab in ((axes[0], "none", "(a)"), (axes[1], "zv", "(b)")):
        s = d[shaper]
        bins = np.linspace(min(s["random"].min(), s["lhs"].min()) * 0.95, s["used"] * 1.08, 28)
        ax.hist(s["random"], bins=bins, color=COLORS["grey"], alpha=0.55, label="random (300)")
        ax.hist(s["lhs"], bins=bins, color=COLORS["twin"], alpha=0.55, label="plain LHS (300)")
        ax.axvline(s["used"], color=COLORS["green"], lw=1.8, label="maximin LHS flown")
        ax.set_xlabel("$\\phi_{\\min}$ (unit cube)")
        ax.set_title(f"{lab} {SHAPER_NAME[shaper]}: {s['n']} points in {s['d']}-D", fontsize=8.5,
                     loc="left")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.annotate(f"{s['used']:.3f}", (s["used"], ax.get_ylim()[1] * 0.92), xytext=(-4, 0),
                    textcoords="offset points", ha="right", fontsize=7.5, color=COLORS["green"])
    axes[0].legend(loc="upper center", fontsize=7, bbox_to_anchor=(1.05, -0.32), ncol=3)
    ax = axes[2]
    names = d["zv_names"]
    i, j = names.index("move_time_s"), names.index("length_m")
    lo, hi = bounds("zv")
    tr, te = d["zv_train"], d["zv_test"]
    ax.scatter(lo[i] + tr[:, i] * (hi[i] - lo[i]), lo[j] + tr[:, j] * (hi[j] - lo[j]), s=4,
               color=COLORS["twin"], alpha=0.6, lw=0, label=f"training ({len(tr)})")
    ax.scatter(lo[i] + te[:, i] * (hi[i] - lo[i]), lo[j] + te[:, j] * (hi[j] - lo[j]), s=9,
               color=COLORS["orange"], marker="x", lw=0.8, label=f"held-out test ({len(te)})")
    ax.set_xlabel("move time $T_m$ (s)")
    ax.set_ylabel("cable length $L$ (m)")
    ax.set_title("(c) ZV design, one 2-D projection", fontsize=8.5, loc="left")
    ax.legend(loc="upper center", fontsize=7, bbox_to_anchor=(0.5, -0.32), ncol=2, handletextpad=0.2)
    fig.subplots_adjust(wspace=0.38)
    save(fig, "fig_surrogate_doe")
    return {k: {kk: vv for kk, vv in v.items() if kk not in ("random", "lhs")}
            for k, v in d.items() if k in ("none", "zv")}


# ============================================================================= learning curves
def learning_data() -> dict:
    lc = pd.read_csv(RES / "learning_curves.csv")
    g = lc.groupby(["shaper", "output", "family", "n_eff"]).rmse
    curves = g.agg(["median", "min", "max", "count"]).reset_index()
    mc = pd.read_csv(RES / "model_comparison.csv")
    base = mc[mc.model == "mean baseline"].set_index(["shaper", "output"]).rmse.to_dict()
    slopes = {}
    for (shaper, output, family), c in curves.groupby(["shaper", "output", "family"]):
        c = c.sort_values("n_eff")
        slopes[(shaper, output, family)] = float(np.polyfit(np.log(c.n_eff), np.log(c["median"]), 1)[0])
    return {"curves": curves, "baseline": base, "slopes": slopes,
            "n_reps": int(lc.rep.nunique()), "sizes": sorted(lc.n.unique().tolist())}


def fig_surrogate_learning(d: dict | None = None) -> dict:
    d = d or learning_data()
    c = d["curves"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9), sharex=True)
    for r, (output, unit) in enumerate((("peak", "°"), ("delivery", "s"))):
        for k, shaper in enumerate(SHAPERS):
            ax = axes[r, k]
            for fam, (label, col, mk) in FAMILY.items():
                s = c[(c.shaper == shaper) & (c.output == output) & (c.family == fam)].sort_values("n_eff")
                ax.fill_between(s.n_eff, s["min"], s["max"], color=col, alpha=0.15, lw=0)
                ax.plot(s.n_eff, s["median"], marker=mk, ms=3.2, color=col, lw=1.1, label=label)
            ax.axhline(d["baseline"][(shaper, output)], color=COLORS["grey"], ls=":", lw=1.0,
                       label="mean baseline")
            slope = d["slopes"][(shaper, output, "gp")]
            ax.text(0.04, 0.05, f"GP: RMSE $\\propto N^{{{slope:.2f}}}$", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=7, color=COLORS["green"],
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10] if output == "peak" else [0.1, 0.2, 0.5, 1, 2]
            lo_, hi_ = ax.get_ylim()
            ax.set_yticks([t for t in ticks if lo_ <= t <= hi_])
            ax.set_yticklabels([f"{t:g}" for t in ticks if lo_ <= t <= hi_])
            if r == 0:
                ax.set_title(SHAPER_NAME[shaper], fontsize=8.5)
            if k == 0:
                ax.set_ylabel(f"test RMSE, {output} ({unit})")
            if r == 1:
                ax.set_xlabel("training flights $N$")
            ax.set_xticks([50, 100, 200, 400, 640])
            ax.set_xticklabels(["50", "100", "200", "400", "640"])
            ax.minorticks_off()
            panel_label(ax, "abcdef"[3 * r + k].join("()"), x=-0.02)
            if shaper == "none":
                ax.text(0.97, 0.80, "400 = all plain\ntraining flights", transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.5, color=COLORS["grey"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    fig.subplots_adjust(hspace=0.22, wspace=0.28, bottom=0.17)
    save(fig, "fig_surrogate_learning")
    gp = c[c.family == "gp"]
    return {"gp_at_max": {f"{r.shaper}/{r.output}": round(float(r["median"]), 3)
                          for _, r in gp.loc[gp.groupby(["shaper", "output"]).n_eff.idxmax()].iterrows()},
            "gp_slopes": {f"{s}/{o}": round(v, 2) for (s, o, f), v in d["slopes"].items() if f == "gp"},
            "poly_slopes": {f"{s}/{o}": round(v, 2) for (s, o, f), v in d["slopes"].items() if f == "poly"}}


# ============================================================================= what the GP learned
def _gp(model):
    """The GpSurrogate inside a (possibly log-target) output model."""
    return getattr(model, "inner", model)


def ard_data() -> dict:
    with open(SUR / "forecaster.pkl", "rb") as f:
        state = pickle.load(f)
    out = {}
    for shaper in SHAPERS:
        om = state["models"][shaper]
        for output, model in (("peak", om.peak), ("delivery", om.delivery)):
            gp = _gp(model)
            out[(shaper, output)] = {
                "names": list(input_names(shaper)), "length_scales": np.asarray(gp.length_scales, float),
                "noise_std": float(gp.noise_std), "log_target": model is not gp}
    return out


def fig_surrogate_ard(d: dict | None = None) -> dict:
    d = d or ard_data()
    cols = list(input_names("zv"))
    rows = [(s, o) for o in ("peak", "delivery") for s in SHAPERS]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, key in enumerate(rows):
        for name, ls in zip(d[key]["names"], d[key]["length_scales"]):
            M[i, cols.index(name)] = ls
    fig, ax = plt.subplots(figsize=(FULL * 0.78, 2.5))
    rel = np.log10(1.0 / M)
    im = ax.imshow(rel, cmap="Greens", vmin=np.nanmin(rel), vmax=np.nanmax(rel), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = M[i, j]
                txt = f"{v:.1f}" if v < 10 else f"{v:.0f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                        color="white" if rel[i, j] > np.nanmean(rel) + 0.35 else "black")
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=7.5, color=COLORS["grey"])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([INPUT_LABEL[c] for c in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{SHAPER_NAME[s]} {o}" for s, o in rows])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("relevance $\\log_{10}(1/\\ell)$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("ARD length scale $\\ell$ of each input (standardised inputs; small = influential)",
                 fontsize=8)
    save(fig, "fig_surrogate_ard")
    return {f"{s}/{o}": dict(zip(v["names"], np.round(v["length_scales"], 1).tolist()))
            for (s, o), v in d.items()}


# ============================================================================= sample sizes
def oc_data(p_true=None) -> dict:
    """Probability that a route with true exceedance p passes the decision's tests: at most
    floor(0.05 n) exceedances in n samples (selection: n = 40, confirmation: n = 100)."""
    p = np.linspace(0.0, 0.25, 501) if p_true is None else np.asarray(p_true, float)
    k_sel, k_conf = int(np.floor(P_MAX * N_SELECT + 1e-9)), int(np.floor(P_MAX * N_CONFIRM + 1e-9))
    sel = binom.cdf(k_sel, N_SELECT, p)
    conf = binom.cdf(k_conf, N_CONFIRM, p)
    se = {n: float(np.sqrt(P_MAX * (1 - P_MAX) / n)) for n in (N_SELECT, N_CONFIRM, 120, 200)}
    at = {f"{q:.2f}": {"select": float(binom.cdf(k_sel, N_SELECT, q)),
                       "confirm": float(binom.cdf(k_conf, N_CONFIRM, q)),
                       "both": float(binom.cdf(k_sel, N_SELECT, q) * binom.cdf(k_conf, N_CONFIRM, q))}
          for q in (0.03, 0.05, 0.10, 0.15)}
    return {"p": p, "select": sel, "confirm": conf, "both": sel * conf, "k_select": k_sel,
            "k_confirm": k_conf, "se_at_5pct": se, "at": at}


def fig_sampling_oc(d: dict | None = None) -> dict:
    d = d or oc_data()
    fig, ax = plt.subplots(figsize=(HALF * 1.25, 2.4))
    ax.plot(d["p"], d["select"], color=COLORS["twin"], label=f"selection: $\\leq${d['k_select']} of {N_SELECT}")
    ax.plot(d["p"], d["confirm"], color=COLORS["orange"],
            label=f"confirmation: $\\leq${d['k_confirm']} of {N_CONFIRM}")
    ax.plot(d["p"], d["both"], color=COLORS["green"], lw=1.8, label="both (independent samples)")
    ax.axvline(P_MAX, color=COLORS["limit"], ls=":", lw=1.0)
    ax.text(P_MAX + 0.003, 0.97, "limit 0.05", color=COLORS["limit"], fontsize=7, va="top")
    for q in (0.10,):
        a = d["at"][f"{q:.2f}"]
        ax.plot([q, q, q], [a["select"], a["confirm"], a["both"]], "k.", ms=4)
        ax.annotate(f"true 10 %: passes {a['select']:.0%} / {a['confirm']:.0%} / {a['both']:.0%}",
                    (q, a["select"]), xytext=(10, 6), textcoords="offset points", fontsize=7)
    ax.set_xlabel("true exceedance probability of a route")
    ax.set_ylabel("probability of being\naccepted")
    ax.set_xlim(0, 0.25)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=7, bbox_to_anchor=(1.0, 0.86))
    save(fig, "fig_sampling_oc")
    return {"k_select": d["k_select"], "k_confirm": d["k_confirm"], "se_at_5pct": d["se_at_5pct"],
            "at": d["at"]}


# ============================================================================= several metrics
MODEL_ORDER = ("mean baseline", "poly", "rbf", "mlp", "gp")
MODEL_NAME = {"mean baseline": "mean baseline", "poly": "polynomial", "rbf": "cubic RBF",
              "mlp": "MLP", "gp": "Gaussian process"}
UNIT = {"peak": "$^\\circ$", "delivery": "s"}


def metrics_table_data() -> pd.DataFrame:
    """Test-set scores of every model family (docs/surrogate/results/model_comparison.csv:
    RMSE, MAE, MaxAE, R^2, NRMSE as defined in twin_core/surrogate/scores.py)."""
    mc = pd.read_csv(RES / "model_comparison.csv")
    return mc[["shaper", "output", "model", "rmse", "mae", "maxae", "r2", "nrmse"]].copy()


def write_metrics_table(df: pd.DataFrame | None = None, path: Path | None = None) -> Path:
    df = metrics_table_data() if df is None else df
    path = Path(path or (OUT_FIG / "tab_surrogate_metrics.tex"))
    lines = ["% generated by experiments/report_figures_surrogate.py from "
             "docs/surrogate/results/model_comparison.csv -- do not edit",
             "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
             "Shaper & Model & RMSE & MAE & MaxAE & $R^2$ & NRMSE \\\\"]
    for output, title in (("peak", "Peak swing ($^\\circ$)"), ("delivery", "Delivery time (s)")):
        lines += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{title}}}}} \\\\"]
        for shaper in SHAPERS:
            sub = df[(df.shaper == shaper) & (df.output == output)].set_index("model")
            models = sub.drop(index="mean baseline", errors="ignore")
            # the best value of every metric among the four model families is bold
            best = {c: (models[c].idxmax() if c == "r2" else models[c].idxmin())
                    for c in ("rmse", "mae", "maxae", "r2", "nrmse")}
            for k, model in enumerate(m for m in MODEL_ORDER if m in sub.index):
                r = sub.loc[model]
                cells = []
                for c, fmt in (("rmse", ".3f"), ("mae", ".3f"), ("maxae", ".2f"), ("r2", ".3f"),
                               ("nrmse", ".3f")):
                    txt = format(r[c], fmt)
                    if c == "r2" and abs(r[c]) < 5e-4:  # the mean baseline: R^2 is 0 up to rounding
                        txt = "0.000"
                    cells.append(f"\\textbf{{{txt}}}" if best[c] == model else txt)
                lines.append(f"{SHAPER_NAME[shaper] if k == 0 else ''} & {MODEL_NAME[model]} & "
                             + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _crps_gauss(y, mu, sd):
    """Closed-form CRPS of a normal predictive distribution (lower is better, units of y)."""
    from scipy.stats import norm

    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def gp_uncertainty_data() -> dict:
    """The deployed GPs on the held-out test flights, scored as probabilistic forecasts: bias,
    RMSE, coverage of the +-1 sigma and +-2 sigma intervals, sharpness (mean sigma), CRPS and the
    rank correlation between |error| and sigma; plus the calibration curve."""
    from scipy.stats import norm, spearmanr

    from twin_core.surrogate.forecaster import SurrogateForecaster
    from twin_core.surrogate.train import arrays

    df = pd.read_parquet(SUR / "design.parquet")
    fc = SurrogateForecaster.load(SUR / "forecaster.pkl", noise=None)
    nominal = np.linspace(0.01, 0.99, 99)
    z_nom = norm.ppf((1 + nominal) / 2)
    rows, curves = [], {}
    for s in SHAPERS:
        X, peak, deliv, sub = arrays(df, s, "test")
        pk, pk_sd, dl, dl_sd = fc.predict(s, X)
        if fc.models[s].delivery_after_route:
            dl = dl + sub["total_duration_s"].to_numpy()
        for output, y, mu, sd in (("peak", peak, pk, pk_sd), ("delivery", deliv, dl, dl_sd)):
            y, mu, sd = (np.asarray(v, float) for v in (y, mu, sd))
            e = mu - y
            az = np.abs(e) / sd
            rows.append({"shaper": s, "output": output, "n": len(y), "bias": float(e.mean()),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
                         "cover1": float(np.mean(az <= 1.0)), "cover2": float(np.mean(az <= 2.0)),
                         "sharpness": float(np.mean(sd)), "crps": float(np.mean(_crps_gauss(y, mu, sd))),
                         "spearman": float(spearmanr(np.abs(e), sd).statistic)})
            curves[(s, output)] = np.array([np.mean(az <= z) for z in z_nom])
    return {"table": pd.DataFrame(rows), "nominal": nominal, "curves": curves,
            "nominal_1sigma": float(norm.cdf(1) - norm.cdf(-1)),
            "nominal_2sigma": float(norm.cdf(2) - norm.cdf(-2))}


def write_gp_uncertainty_table(d: dict | None = None, path: Path | None = None) -> Path:
    d = d or gp_uncertainty_data()
    t = d["table"].copy()
    t["_o"] = t.output.map({"peak": 0, "delivery": 1})
    t["_s"] = t.shaper.map({s: i for i, s in enumerate(SHAPERS)})
    t = t.sort_values(["_o", "_s"]).reset_index(drop=True)
    path = Path(path or (OUT_FIG / "tab_gp_uncertainty.tex"))
    lines = ["% generated by experiments/report_figures_surrogate.py (deployed GPs on the "
             "held-out test flights) -- do not edit",
             "\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
             "Output & Shaper & Bias & RMSE & within $\\pm1\\sigma$ & within $\\pm2\\sigma$ & "
             "mean $\\sigma$ & CRPS & $\\rho_s(|e|,\\sigma)$ \\\\",
             f" & nominal & 0 & & {100 * d['nominal_1sigma']:.1f}\\,\\% & "
             f"{100 * d['nominal_2sigma']:.1f}\\,\\% & & & \\\\", "\\midrule"]
    for k, r in enumerate(t.itertuples()):
        out = (("peak swing (" + UNIT["peak"] + ")") if r.output == "peak" else "delivery (s)")
        first = k == 0 or t.iloc[k - 1].output != r.output
        if first and k:
            lines.append("\\midrule")
        lines.append(f"{out if first else ''} & {SHAPER_NAME[r.shaper]} & {r.bias:+.3f} & "
                     f"{r.rmse:.3f} & {100 * r.cover1:.1f}\\,\\% & {100 * r.cover2:.1f}\\,\\% & "
                     f"{r.sharpness:.3f} & {r.crps:.3f} & {r.spearman:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fig_surrogate_calibration(d: dict | None = None) -> dict:
    d = d or gp_uncertainty_data()
    fig, ax = plt.subplots(figsize=(HALF * 1.2, 2.55))
    ax.plot([0, 1], [0, 1], color=COLORS["grey"], ls=":", lw=1.0, label="perfectly calibrated")
    styles = {"peak": "-", "delivery": "--"}
    colors = {"none": COLORS["unshaped"], "zv": COLORS["zv"], "zvd": COLORS["zvd"]}
    for (s, o), c in d["curves"].items():
        ax.plot(d["nominal"], c, color=colors[s], ls=styles[o], lw=1.1,
                label=f"{SHAPER_NAME[s]} {o}")
    ax.set_xlabel("nominal probability of the central interval")
    ax.set_ylabel("observed fraction of\ntest flights inside")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.5, handlelength=2.2)
    save(fig, "fig_surrogate_calibration")
    write_gp_uncertainty_table(d)
    write_metrics_table()
    t = d["table"]
    return {f"{r.shaper}/{r.output}": {k: round(getattr(r, k), 3) for k in
                                       ("bias", "rmse", "cover1", "cover2", "sharpness", "crps", "spearman")}
            for r in t.itertuples()}


FIGURES = {"fig_surrogate_doe": fig_surrogate_doe, "fig_surrogate_learning": fig_surrogate_learning,
           "fig_surrogate_ard": fig_surrogate_ard, "fig_sampling_oc": fig_sampling_oc,
           "fig_surrogate_calibration": fig_surrogate_calibration}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=None)
    args = ap.parse_args()
    apply()
    for name in args.only or FIGURES:
        print(name, json.dumps(FIGURES[name](), default=float, indent=1))


if __name__ == "__main__":
    main()
