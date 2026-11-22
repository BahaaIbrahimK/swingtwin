"""Surrogate study (AE 541 M3 / Assignment 2), with the methodology of Assignment 1.

    .venv/Scripts/python experiments/surrogate_study.py

Needs data/sim/surrogate/design.parquet (and noise.parquet for the noise term), made by
experiments/surrogate_generate_data.py. Writes the figures to docs/surrogate/figures/, the
numbers to docs/surrogate/results/ and the chosen forecaster to
data/sim/surrogate/forecaster.pkl. Test data are never used for fitting or selection.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # timings are single-threaded; the CPU is shared
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from twin_core.decision.api import PayloadBelief  # noqa: E402
from twin_core.decision.routes import SHAPERS  # noqa: E402
from twin_core.models.params import load_config  # noqa: E402
from twin_core.surrogate import doe  # noqa: E402
from twin_core.surrogate.domain import LABELS, bounds, input_names  # noqa: E402
from twin_core.surrogate.forecaster import OutputModels, SurrogateForecaster  # noqa: E402
from twin_core.surrogate.models import (  # noqa: E402
    GpSurrogate,
    LogTarget,
    MlpSurrogate,
    PolynomialSurrogate,
    RbfSurrogate,
    select_gp_target,
    select_mlp,
    select_polynomial,
    select_rbf,
)
from twin_core.surrogate.noise import (  # noqa: E402
    AdditiveNoise,
    NoiseTerm,
    QuantileNoise,
    score_noise_model,
)
from twin_core.surrogate.scores import baseline_scores, coverage, regression_scores  # noqa: E402
from twin_core.surrogate.train import arrays  # noqa: E402
from twin_core.surrogate.validation_cases import NOMINAL, designed_route  # noqa: E402

# ----------------------------------------------------------------------------- configuration
REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
DATA = REPO / "data" / "sim" / "surrogate"
DOCS = REPO / "docs" / "surrogate"
FIG, RES = DOCS / "figures", DOCS / "results"
SEED = 7
WORKERS = 4
FAMILIES = ("poly", "rbf", "gp", "mlp")
OUTPUTS = ("peak", "delivery")
POLY_DEGREES = {"none": range(1, 7), "zv": range(1, 6), "zvd": range(1, 6)}
GP_RESTARTS = 2  # main fit; the sweeps use 1
N_SWEEP = (50, 100, 200, 400, 640)
SWEEP_REPEATS = 3
DOE_REALIZATIONS = 300
EXTRAP_BOX = {"move_time_s": (1.75, 3.5), "length_m": (0.15, 0.325)}  # reduced training box
DECISION_DURATIONS = np.round(np.linspace(1.2, 3.4, 9), 3)  # 9 durations x 3 shapers
DECISION_DISTANCE = 1.0
DECISION_SAMPLES = 200
DECISION_BUDGET_S = 1.0  # operating point: best accuracy within this (half of the 2 s budget)
COLORS = {"poly": "#2a78d6", "rbf": "#eb6834", "gp": "#1baf7a", "mlp": "#eda100"}
SHAPER_COLORS = {"none": "#2a78d6", "zv": "#eb6834", "zvd": "#1baf7a"}
NAMES = {"poly": "polynomial", "rbf": "cubic RBF", "gp": "GP (Matern 5/2, ARD)", "mlp": "MLP",
         "none": "plain", "zv": "ZV", "zvd": "ZVD", "peak": "peak swing (deg)",
         "delivery": "delivery time (s)"}
# ---------------------------------------------------------------------------------------------

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9893", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2.0, "lines.markersize": 6})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def plain_log_ticks(ax, x_values=None):
    """Readable log axes: x ticks at the given values, y ticks at 1-2-5, no minor labels."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    if x_values is not None:
        ax.set_xticks(sorted(set(x_values)))
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(NullFormatter())


def ys(df, shaper, split):
    X, peak, deliv, sub = arrays(df, shaper, split)
    return X, {"peak": peak, "delivery": deliv}, sub


# ----------------------------------------------------------------------------- 1. data
def data_summary(df: pd.DataFrame) -> dict:
    out = {"cases": len(df), "per_shaper": {}}
    for s in SHAPERS:
        sub = df[df.shaper == s]
        fin = ~sub.censored
        out["per_shaper"][s] = {
            "train": int((sub.split == "train").sum()), "test": int((sub.split == "test").sum()),
            "censored": int(sub.censored.sum()), "capped_cases": int((sub.capped_ticks > 0).sum()),
            "min_tension_n": float(sub.min_tension_n.min()),
            "peak_range_deg": [float(sub.peak_swing_deg.min()), float(sub.peak_swing_deg.max())],
            "delivery_range_s": [float(sub.delivery_time_s[fin].min()),
                                 float(sub.delivery_time_s[fin].max())]}
    out["cost"] = {
        "wall_s_per_case_per_core_mean": float(df.wall_s.mean()),
        "wall_s_per_case_per_core_median": float(df.wall_s.median()),
        "sim_seconds_mean": float(df.sim_seconds.mean()),
        "wall_per_sim_second": float((df.wall_s / df.sim_seconds).mean()),
        "core_hours_total": float(df.wall_s.sum() / 3600)}
    return out


# ----------------------------------------------------------------------------- 2. design
def doe_study(df: pd.DataFrame, rng) -> dict:
    res = {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (shaper, d) in zip(axes[:2], (("none", 5), ("zv", 7))):
        n = int((df.shaper == shaper).sum())
        cmp = doe.compare_designs(n, d, DOE_REALIZATIONS, rng)
        lo, hi = bounds(shaper)
        U = (df[df.shaper == shaper][list(input_names(shaper))].to_numpy() - lo) / (hi - lo)
        used = doe.min_pairwise_distance(U)
        res[shaper] = {"n": n, "d": d, "phi_used": used,
                       "random_median": float(np.median(cmp["random"])),
                       "random_p5": float(np.quantile(cmp["random"], 0.05)),
                       "lhs_median": float(np.median(cmp["lhs"])),
                       "lhs_p5": float(np.quantile(cmp["lhs"], 0.05)),
                       "lhs_max": float(np.max(cmp["lhs"]))}
        bins = np.linspace(0, max(cmp["lhs"].max(), used) * 1.05, 40)
        ax.hist(cmp["random"], bins, color="#2a78d6", alpha=0.7, label="random")
        ax.hist(cmp["lhs"], bins, color="#eb6834", alpha=0.7, label="LHS")
        ax.axvline(used, color="#0b0b0b", ls="--", lw=1.2, label="maximin LHS used")
        ax.set(xlabel=r"minimum pairwise distance $\phi_{min}$ (unit cube)",
               ylabel=f"count of {DOE_REALIZATIONS} designs",
               title=f"{NAMES[shaper]}: N = {n}, {d} inputs")
        ax.legend()
    sub = df[df.shaper == "zv"]
    for split, c, mk in (("train", "#2a78d6", "o"), ("test", "#eb6834", "s")):
        s = sub[sub.split == split]
        axes[2].scatter(s.move_time_s, s.length_m, s=10, c=c, marker=mk, label=split,
                        edgecolors="white", linewidths=0.4)
    axes[2].set(xlabel=LABELS["move_time_s"], ylabel=LABELS["length_m"],
                title="ZV design, one 2-D projection")
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "fig01_doe")
    return res


# ----------------------------------------------------------------------------- 3. models
def fit_job(args):
    """One (shaper, output, family) model with its training-only selection."""
    shaper, output, family, df = args
    X, y, _ = ys(df, shaper, "train")
    Xt, yt, _ = ys(df, shaper, "test")
    y, yt = y[output], yt[output]
    t = time.perf_counter()
    info = {}
    if family == "poly":
        sel = select_polynomial(X, y, POLY_DEGREES[shaper], seed=SEED)
        model, info["table"] = sel.best, sel.table
        for row in sel.table:  # test error per degree: a diagnostic only, never used to choose
            row["test_rmse"] = regression_scores(
                yt, PolynomialSurrogate(row["degree"]).fit(X, y).predict(Xt))["rmse"]
        info["degree"] = model.degree
    elif family == "rbf":
        sel = select_rbf(X, y, seed=SEED)
        model, info["table"], info["smoothing"] = sel.best, sel.table, sel.best.smoothing
    elif family == "gp":
        sel = select_gp_target(X, y, seed=SEED)
        gp = GpSurrogate(n_restarts=GP_RESTARTS, seed=SEED)
        model = (LogTarget(gp) if sel.best == "log" else gp).fit(X, y)
        info.update(table=sel.table, target=sel.best,
                    length_scales=[float(v) for v in model.length_scales],
                    noise_std=model.noise_std if sel.best == "identity" else None,
                    noise_std_log=model.noise_std if sel.best == "log" else None)
    else:
        sel = select_mlp(X, y, seed=SEED)
        model, info["table"], info["alpha"] = sel.best, sel.table, sel.best.alpha
    fit_s = time.perf_counter() - t
    mu = model.predict(Xt)
    out = {"shaper": shaper, "output": output, "family": family, "model": model, "info": info,
           "fit_s": fit_s, "n_train": len(X), "test_pred": mu, "test_y": yt,
           "scores": regression_scores(yt, mu), "baseline": baseline_scores(y, yt)}
    if family == "gp":
        _, sd = model.predict(Xt, return_std=True)
        out["test_sd"] = sd
    return out


def fit_all(df, pool) -> dict:
    jobs = [(s, o, f, df) for s in SHAPERS for o in OUTPUTS for f in FAMILIES]
    return {(r["shaper"], r["output"], r["family"]): r for r in pool.map(fit_job, jobs)}


def model_table(fits) -> pd.DataFrame:
    rows = []
    for (s, o, f), r in fits.items():
        rows.append({"shaper": s, "output": o, "model": f, **{k: r["scores"][k] for k in
                     ("rmse", "mae", "r2", "maxae", "nrmse")}, "fit_s": r["fit_s"],
                     "setting": json.dumps({k: v for k, v in r["info"].items()
                                            if k in ("degree", "smoothing", "target", "alpha")})})
        if f == FAMILIES[0]:
            b = r["baseline"]
            rows.append({"shaper": s, "output": o, "model": "mean baseline",
                         **{k: b[k] for k in ("rmse", "mae", "r2", "maxae", "nrmse")},
                         "fit_s": 0.0, "setting": ""})
    return pd.DataFrame(rows)


def degree_figure(fits):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for j, s in enumerate(SHAPERS):
        for i, o in enumerate(OUTPUTS):
            r = fits[(s, o, "poly")]
            t = pd.DataFrame(r["info"]["table"])
            ax = axes[i, j]
            ax.semilogy(t.degree, t.train_rmse, "o-", color="#2a78d6", label="train")
            ax.semilogy(t.degree, t.cv_rmse, "s-", color="#eb6834", label="5-fold CV (selects)")
            ax.semilogy(t.degree, t.test_rmse, "^:", color="#52514e", lw=1.2,
                        label="test (diagnostic only)")
            ax.axvline(r["info"]["degree"], color="#0b0b0b", lw=0.8, ls="--")
            n_fold = int(0.8 * r["n_train"])  # rows in one 5-fold CV training fold
            under = [p for p, nt in zip(t.degree, t.n_terms) if nt > n_fold]
            if under:
                ax.axvspan(min(under) - 0.5, max(t.degree) + 0.5, color="#f0efec", zorder=0)
            floor = 0.3 * min(t.cv_rmse.min(), t.test_rmse.min(),
                              t.train_rmse[t.train_rmse > 1e-6].min())
            ax.set_ylim(bottom=floor)
            if (t.train_rmse < floor).any():  # interpolating fits: train error at round-off
                p0 = int(t.degree[t.train_rmse < floor].min())
                ax.annotate("train RMSE\n-> round-off", (p0, floor), textcoords="offset points",
                            xytext=(7, 8), fontsize=7, color="#2a78d6", ha="left")
            ax.set(xlabel="polynomial degree p", ylabel=f"RMSE, {NAMES[o]}",
                   title=f"{NAMES[s]}: {NAMES[o].split(' (')[0]}")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Polynomial degree by training-only CV (shaded: more terms than rows in a CV "
                 "fold, under-determined)", fontsize=9)
    fig.tight_layout()
    save(fig, "fig02_degree_sweep")


def parity_figure(fits, output):
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.2))
    for i, s in enumerate(SHAPERS):
        for j, f in enumerate(FAMILIES):
            r = fits[(s, output, f)]
            ax = axes[i, j]
            y, p = r["test_y"], r["test_pred"]
            lim = [min(y.min(), p.min()), max(y.max(), p.max())]
            ax.plot(lim, lim, color="#9a9893", lw=1)
            ax.scatter(y, p, s=12, color=COLORS[f], edgecolors="white", linewidths=0.4)
            sc = r["scores"]
            ax.set_title(f"{NAMES[s]}, {NAMES[f]}\nRMSE {sc['rmse']:.2f}, R² {sc['r2']:.3f}",
                         fontsize=8)
            ax.set(xlabel=f"simulated {NAMES[output]}", ylabel=f"predicted {NAMES[output]}")
    fig.suptitle(f"Parity on the held-out test set: {NAMES[output]}", fontsize=10)
    fig.tight_layout()
    save(fig, f"fig03_parity_{output}")


def gp_uncertainty(fits) -> dict:
    res = {}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for j, s in enumerate(SHAPERS):
        for i, o in enumerate(OUTPUTS):
            r = fits[(s, o, "gp")]
            err = np.abs(r["test_y"] - r["test_pred"])
            sd = r["test_sd"]
            rho = spearmanr(sd, err).statistic
            key = f"{s}/{o}"
            res[key] = {"spearman": float(rho),
                        "cov_1sd": coverage(r["test_y"], r["test_pred"], sd, 1),
                        "cov_2sd": coverage(r["test_y"], r["test_pred"], sd, 2),
                        "median_sd": float(np.median(sd)), "rmse": r["scores"]["rmse"]}
            ax = axes[i, j]
            ax.scatter(sd, err, s=12, color=COLORS["gp"], edgecolors="white", linewidths=0.4)
            m = max(sd.max(), err.max()) * 1.05
            ax.plot([0, m / 2], [0, m], color="#52514e", lw=1, ls="--",
                    label=r"$|e| = 2\hat\sigma$")
            ax.set(xlabel=r"GP predictive std $\hat\sigma$", ylabel="|test error|",
                   title=f"{NAMES[s]}, {NAMES[o].split(' (')[0]}: Spearman {rho:.2f}, "
                         f"{100 * res[key]['cov_2sd']:.0f}% within 2σ")
            ax.title.set_fontsize(8)
            if i == 0 and j == 0:
                ax.legend()
    fig.tight_layout()
    save(fig, "fig05_gp_sigma_vs_error")
    return res


# ----------------------------------------------------------------------------- 4. learning curves
def _degree_for_n(degree, d, n):
    while degree > 1 and comb(d + degree, degree) > n / 2:  # keep >= 2 rows per coefficient
        degree -= 1
    return degree


def sweep_job(args):
    shaper, output, family, n, rep, df, setting = args
    X, y, _ = ys(df, shaper, "train")
    Xt, yt, _ = ys(df, shaper, "test")
    y, yt = y[output], yt[output]
    n_eff = min(n, len(X))
    idx = np.random.default_rng([SEED, rep, n]).choice(len(X), n_eff, replace=False)
    X, y = X[idx], y[idx]
    t = time.perf_counter()
    if family == "poly":
        model = PolynomialSurrogate(_degree_for_n(setting["degree"], X.shape[1], n_eff)).fit(X, y)
    elif family == "rbf":
        model = RbfSurrogate(setting["smoothing"]).fit(X, y)
    elif family == "gp":
        gp = GpSurrogate(n_restarts=1, seed=SEED + rep)
        model = (LogTarget(gp) if setting["target"] == "log" else gp).fit(X, y)
    else:
        model = MlpSurrogate(alpha=setting["alpha"], seed=SEED + rep).fit(X, y)
    fit_s = time.perf_counter() - t
    sc = regression_scores(yt, model.predict(Xt))
    return {"shaper": shaper, "output": output, "family": family, "n": n, "n_eff": n_eff,
            "rep": rep, "rmse": sc["rmse"], "maxae": sc["maxae"], "fit_s": fit_s,
            "degree": getattr(model, "degree", None), "model": model if rep == 0 else None}


def learning_curves(df, fits, pool):
    jobs = []
    for s in SHAPERS:
        for o in OUTPUTS:
            for f in FAMILIES:
                setting = fits[(s, o, f)]["info"]
                for n in N_SWEEP:
                    for rep in range(SWEEP_REPEATS):
                        jobs.append((s, o, f, n, rep, df, setting))
    rows = list(pool.map(sweep_job, jobs, chunksize=1))
    models = {(r["shaper"], r["output"], r["family"], r["n"]): r["model"]
              for r in rows if r["rep"] == 0}
    for r in rows:
        r.pop("model", None)
    lc = pd.DataFrame(rows)
    learning_curve_figure(lc, {(s, o): fits[(s, o, "poly")]["baseline"]["rmse"]
                               for s in SHAPERS for o in OUTPUTS})
    return lc, models


def learning_curve_figure(lc: pd.DataFrame, baselines: dict):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for j, s in enumerate(SHAPERS):
        for i, o in enumerate(OUTPUTS):
            ax = axes[i, j]
            for f in FAMILIES:
                g = lc[(lc.shaper == s) & (lc.output == o) & (lc.family == f)].groupby("n_eff").rmse
                med, lo, hi = g.median(), g.min(), g.max()
                ax.loglog(med.index, med.values, "o-", color=COLORS[f], label=NAMES[f])
                ax.fill_between(med.index, lo.values, hi.values, color=COLORS[f], alpha=0.15, lw=0)
            ax.axhline(baselines[(s, o)], color="#52514e", ls=":", lw=1.2, label="mean baseline")
            ax.set(xlabel="training samples N", ylabel=f"test RMSE, {NAMES[o]}",
                   title=f"{NAMES[s]}: {NAMES[o].split(' (')[0]}")
            plain_log_ticks(ax, lc[lc.shaper == s].n_eff)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Learning curves (median and range of {SWEEP_REPEATS} random training "
                 "subsets; fixed held-out test set)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig06_learning_curves")


# ----------------------------------------------------------------------------- 5. extrapolation
def extrapolation(df) -> pd.DataFrame:
    rows = []
    for s in SHAPERS:
        names = list(input_names(s))
        sub = df[df.shaper == s]
        inside = np.ones(len(sub), bool)
        for k, (lo, hi) in EXTRAP_BOX.items():
            inside &= (sub[k] >= lo).to_numpy() & (sub[k] <= hi).to_numpy()
        train = inside & (sub.split == "train").to_numpy()
        unseen = ~train
        X, Xa = sub[names].to_numpy()[train], sub[names].to_numpy()
        _, yall, _ = ys(df, s, None)
        for o in OUTPUTS:
            y = yall[o]
            for f in ("gp", "poly"):
                if f == "gp":
                    m = GpSurrogate(n_restarts=1, seed=SEED).fit(X, y[train])
                else:
                    m = select_polynomial(X, y[train], range(1, 4), seed=SEED).best
                e = y - m.predict(Xa)
                for region, mask in (("inside", unseen & inside), ("outside", unseen & ~inside)):
                    rows.append({"shaper": s, "output": o, "model": f, "region": region,
                                 "n_train": int(train.sum()), "n": int(mask.sum()),
                                 "rmse": float(np.sqrt(np.mean(e[mask] ** 2))),
                                 "maxae": float(np.max(np.abs(e[mask])))})
                if f == "gp" and o == "peak" and s == "zv":
                    extrapolation_figure(sub[unseen], np.abs(e[unseen]))
    return pd.DataFrame(rows)


def extrapolation_figure(points: pd.DataFrame, abs_err: np.ndarray):
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    sc = ax.scatter(points.move_time_s, points.length_m, c=abs_err, s=14, cmap="viridis", vmin=0)
    (t0, t1), (l0, l1) = EXTRAP_BOX["move_time_s"], EXTRAP_BOX["length_m"]
    ax.add_patch(plt.Rectangle((t0, l0), t1 - t0, l1 - l0, fill=False, ec="#e34948", lw=1.5))
    ax.text(t0, l1, " training box", color="#e34948", fontsize=8, va="bottom", ha="left",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.8})
    fig.colorbar(sc, ax=ax, label="|error| of peak swing (deg)")
    ax.set(xlabel=LABELS["move_time_s"], ylabel=LABELS["length_m"],
           title="ZV peak swing, GP trained inside the red box:\nerror on all unseen points")
    fig.tight_layout()
    save(fig, "fig07_extrapolation")


def extrapolation_zv_peak_figure(df):
    """Redraw fig07 alone (the same fit as in ``extrapolation``)."""
    s = "zv"
    sub = df[df.shaper == s]
    inside = np.ones(len(sub), bool)
    for k, (lo, hi) in EXTRAP_BOX.items():
        inside &= (sub[k] >= lo).to_numpy() & (sub[k] <= hi).to_numpy()
    train = inside & (sub.split == "train").to_numpy()
    names = list(input_names(s))
    y = sub.peak_swing_deg.to_numpy()
    m = GpSurrogate(n_restarts=1, seed=SEED).fit(sub[names].to_numpy()[train], y[train])
    e = y - m.predict(sub[names].to_numpy())
    extrapolation_figure(sub[~train], np.abs(e[~train]))


# ----------------------------------------------------------------------------- 6. speed-accuracy
def decision_routes():
    return [designed_route(DECISION_DISTANCE, float(T), s, NOMINAL)
            for T in DECISION_DURATIONS for s in SHAPERS]


def time_forecaster(fc: SurrogateForecaster, repeats=5) -> dict:
    belief, routes = PayloadBelief(**NOMINAL), decision_routes()
    rng = np.random.default_rng(SEED)
    fc.forecast_many(routes, belief, DECISION_SAMPLES, rng)  # warm-up
    batched = []
    for _ in range(repeats):
        t = time.perf_counter()
        fc.forecast_many(routes, belief, DECISION_SAMPLES, rng)
        batched.append(time.perf_counter() - t)
    t = time.perf_counter()
    for r in routes:
        fc.forecast(r, belief, DECISION_SAMPLES, rng)
    unbatched = time.perf_counter() - t
    x1 = fc.route_inputs(routes[1], belief.sample(1, rng))[0]
    single = []
    for _ in range(50):
        t = time.perf_counter()
        fc.predict("zv", x1)
        single.append(time.perf_counter() - t)
    n_pred = len(routes) * DECISION_SAMPLES
    return {"decision_s": float(np.median(batched)), "decision_unbatched_s": unbatched,
            "per_prediction_batched_us": 1e6 * float(np.median(batched)) / n_pred,
            "single_call_ms": 1e3 * float(np.median(single)), "n_predictions": n_pred}


def speed_accuracy(df, lc, sweep_models, fits, vehicle_mass, noise) -> pd.DataFrame:
    rows = []
    for f in FAMILIES:
        for n in N_SWEEP:
            models = {s: OutputModels(sweep_models[(s, "peak", f, n)],
                                      sweep_models[(s, "delivery", f, n)]) for s in SHAPERS}
            t = time_forecaster(SurrogateForecaster(models, vehicle_mass, noise=noise))
            g = lc[(lc.family == f) & (lc.n == n) & (lc.rep == 0)]
            acc = {}
            for o in OUTPUTS:
                gg = g[g.output == o].set_index("shaper")
                n_test = {s: len(fits[(s, o, f)]["test_y"]) for s in SHAPERS}
                acc[f"rmse_{o}"] = float(np.sqrt(sum(gg.rmse[s] ** 2 * n_test[s] for s in SHAPERS)
                                                 / sum(n_test.values())))
            rows.append({"family": f, "n_train": n, **acc, **t,
                         "fit_s_total": float(g.fit_s.sum())})
            print(f"  speed {f:5s} N={n:4d}: decision {t['decision_s']:.3f} s, "
                  f"peak RMSE {acc['rmse_peak']:.2f} deg")
    sa = pd.DataFrame(rows)
    sim_s = float(df.wall_s.mean())
    n_pred = int(sa.n_predictions.iloc[0])
    exact = {"family": "exact simulation", "n_train": 0, "rmse_peak": 0.0, "rmse_delivery": 0.0,
             "decision_s": sim_s * n_pred, "decision_4workers_s": sim_s * n_pred / WORKERS,
             "per_prediction_batched_us": sim_s * 1e6, "single_call_ms": sim_s * 1e3,
             "n_predictions": n_pred}
    return pd.concat([sa, pd.DataFrame([exact])], ignore_index=True)


def choose_operating_point(sa: pd.DataFrame) -> dict:
    ok = sa[(sa.family != "exact simulation") & (sa.decision_s <= DECISION_BUDGET_S)]
    best = ok.loc[ok.rmse_peak.idxmin()]
    return {"family": best.family, "n_train": int(best.n_train), "rmse_peak": best.rmse_peak,
            "rmse_delivery": best.rmse_delivery, "decision_s": best.decision_s,
            "rule": f"lowest pooled test RMSE of the peak swing with a full decision "
                    f"<= {DECISION_BUDGET_S} s"}


def pareto_figure(sa: pd.DataFrame, op: dict):
    s = sa[sa.family != "exact simulation"]
    ex = sa[sa.family == "exact simulation"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, o in zip(axes, OUTPUTS):
        pts = s[["decision_s", f"rmse_{o}"]].to_numpy()
        front = [i for i, (t, e) in enumerate(pts)
                 if not np.any((pts[:, 0] <= t) & (pts[:, 1] <= e)
                               & ((pts[:, 0] < t) | (pts[:, 1] < e)))]
        fr = s.iloc[front].sort_values("decision_s")
        ax.step(fr.decision_s, fr[f"rmse_{o}"], where="post", color="#9a9893", lw=1.2,
                label="Pareto front", zorder=1)
        for f in FAMILIES:
            g = s[s.family == f]
            ax.plot(g.decision_s, g[f"rmse_{o}"], "o-", color=COLORS[f], label=NAMES[f], lw=1.2)
        chosen = s[s.family == op["family"]].reset_index(drop=True)
        for k, row in chosen.iterrows():  # N only on the chosen family, alternating sides
            ax.annotate(f"N={int(row.n_train)}", (row.decision_s, row[f"rmse_{o}"]),
                        textcoords="offset points", xytext=(6, 5) if k % 2 == 0 else (6, -11),
                        fontsize=7, color="#52514e")
        ax.axvspan(1.0, 2.0, color="#f0efec", zorder=0, label="decision budget 1-2 s")
        ax.scatter([ex.decision_4workers_s], [0.0], marker="*", s=140, color="#0b0b0b",
                   label=f"exact simulation ({ex.decision_4workers_s / 3600:.1f} h on 4 cores)",
                   clip_on=False, zorder=5)
        sel = s[(s.family == op["family"]) & (s.n_train == op["n_train"])].iloc[0]
        ax.scatter([sel.decision_s], [sel[f"rmse_{o}"]], s=160, facecolors="none",
                   edgecolors="#e34948", lw=2, label="chosen operating point", zorder=6)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set(xlabel=f"time of one decision ({len(DECISION_DURATIONS) * 3} routes x "
                      f"{DECISION_SAMPLES} belief samples), s",
               ylabel=f"pooled test RMSE, {NAMES[o]}",
               title=f"Speed-accuracy: {NAMES[o].split(' (')[0]}")
        if o == "peak":
            ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "fig08_pareto")


# ----------------------------------------------------------------------------- 7. noise term
def noise_study(rng):
    path = DATA / "noise.parquet"
    if not path.exists():
        print("  noise.parquet missing: no noise term")
        return None, {}
    parts = [pd.read_parquet(path).assign(stage="LHS")]
    if (DATA / "noise_targeted.parquet").exists():  # adaptive extension in the 8-15 deg band
        parts.append(pd.read_parquet(DATA / "noise_targeted.parquet").assign(stage="targeted"))
    nz = pd.concat(parts, ignore_index=True)
    cal, val = nz[nz.role == "calibration"], nz[nz.role == "validation"]
    models = {"quantile": QuantileNoise.fit(cal),  # conditional quantiles of p given p0
              "quantile_shaper": QuantileNoise.fit(cal, shapers=("zv", "zvd")),  # + shaper shift
              "max": NoiseTerm.fit(cal),  # max(|p0 + delta|, M), effective delta
              "max_at_peak": NoiseTerm.fit(cal, min_dominated=10**9),  # delta at the peak time
              "additive": AdditiveNoise.fit(cal)}
    res = {"n_calibration_runs": len(cal), "n_validation_runs": len(val),
           "runs_per_stage": nz.stage.value_counts().to_dict(),
           "noise_rms_x_deg": float(nz.noise_rms_x_deg.mean()),
           "noise_rms_y_deg": float(nz.noise_rms_y_deg.mean()),
           "noise_max_median_deg": float(nz.noise_max_deg.median()),
           # does max(|p0 + delta|, M), built from each run's own noise process, give its peak?
           "structure_rmse_deg": float(np.sqrt(np.mean((nz.p_noisy_deg - np.maximum(
               np.abs(nz.p0_deg + nz.noise_at_peak_deg), nz.noise_max_deg)) ** 2))),
           "delivery_noisy_inf_fraction": float(np.mean(~np.isfinite(nz.delivery_noisy_s))),
           "models": {k: m.to_dict() for k, m in models.items()},
           "scores_validation": {k: score_noise_model(m, val, seed=SEED) for k, m in models.items()},
           "scores_calibration": {k: score_noise_model(m, cal, seed=SEED) for k, m in models.items()}}
    chosen = min(models, key=lambda k: res["scores_validation"][k]["crps_deg"])
    res["chosen"] = chosen
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    p0 = np.linspace(0, nz.p0_deg.max() * 1.05, 120)
    titles = {"quantile": "conditional quantiles of p given p0",
              "quantile_shaper": "conditional quantiles of p given p0 and shaper",
              "max": "max(|p0+δ|, M), effective δ", "max_at_peak": "max(|p0+δ|, M), δ at peak",
              "additive": "additive p0 + ε"}
    shown = [chosen] + [k for k in ("max", "additive") if k != chosen][:2]
    for ax, k in zip(axes, shown):
        per_shaper = getattr(models[k], "shapers", ())
        for sh in (SHAPERS if per_shaper else ("none",)):
            smp = models[k].sample(np.repeat(p0, 3000), np.median(nz.window_s), rng,
                                   shaper=sh).reshape(len(p0), 3000)
            q = np.quantile(smp, [0.05, 0.5, 0.95], axis=1)
            c = SHAPER_COLORS[sh] if per_shaper else "#2a78d6"
            tag = f" ({NAMES[sh]})" if per_shaper else ""
            ax.fill_between(p0, q[0], q[2], color=c, alpha=0.12, lw=0, label=f"model 5-95 %{tag}")
            ax.plot(p0, q[1], color=c, label=f"model median{tag}")
        for role, c, mk in (("calibration", "#52514e", "o"), ("validation", "#e34948", "s")):
            g = nz[nz.role == role]
            ax.scatter(g.p0_deg, g.p_noisy_deg, s=10, color=c, marker=mk, label=f"{role} runs",
                       edgecolors="white", linewidths=0.4)
        ax.plot(p0, p0, color="#9a9893", lw=1, ls="--", label="no noise")
        sv = res["scores_validation"][k]
        ax.set(xlabel="noise-free peak swing $p_0$ (deg)", ylabel="noisy peak swing (deg)",
               title=f"{titles[k]}{' (chosen)' if k == chosen else ''}\nheld-out CRPS "
                     f"{sv['crps_deg']:.2f}°, 90 % cover {100 * sv['coverage_90']:.0f} %, "
                     f"P(>15°) {sv['p_exceed15_model']:.2f} (data {sv['p_exceed15_data']:.2f})")
        ax.title.set_fontsize(8)
        if k == chosen:
            ax.legend(fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig09_noise_term")
    return models[chosen], res


# ----------------------------------------------------------------------------- main
def refit_noise_only():
    """Recompute only the noise term (section 7), update summary.json and the saved forecaster.
    A full run gives the same result; this avoids refitting every surrogate."""
    rng = np.random.default_rng(SEED)
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    noise, summary["noise"] = noise_study(rng)
    fc = SurrogateForecaster.load(DATA / "forecaster.pkl", noise=noise)
    fc.meta["noise"] = noise.to_dict()
    summary["deployed_timing"] = time_forecaster(fc)
    fc.save(DATA / "forecaster.pkl")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                      encoding="utf-8")
    print(json.dumps(summary["noise"], indent=2, default=float))


def figures_only():
    """Redraw the figures whose data are saved (fig01, fig06, fig07, fig08) without refitting
    every surrogate; deterministic, so identical to what ``main`` draws."""
    df = pd.read_parquet(DATA / "design.parquet")
    doe_study(df, np.random.default_rng(SEED))
    mc = pd.read_csv(RES / "model_comparison.csv")
    base = mc[mc.model == "mean baseline"].set_index(["shaper", "output"]).rmse.to_dict()
    learning_curve_figure(pd.read_csv(RES / "learning_curves.csv"), base)
    extrapolation_zv_peak_figure(df)
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    pareto_figure(pd.read_csv(RES / "speed_accuracy.csv"), summary["operating_point"])


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    RES.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG)
    df = pd.read_parquet(DATA / "design.parquet")
    print(f"design: {len(df)} cases")
    summary = {"data": data_summary(df)}
    summary["doe"] = doe_study(df, rng)
    print("  DOE done")
    noise, summary["noise"] = noise_study(rng)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fits = fit_all(df, pool)
        print(f"  models fitted ({time.perf_counter() - t0:.0f} s)")
        lc, sweep_models = learning_curves(df, fits, pool)
        print(f"  learning curves done ({time.perf_counter() - t0:.0f} s)")
    table = model_table(fits)
    table.to_csv(RES / "model_comparison.csv", index=False)
    degree_figure(fits)
    for o in OUTPUTS:
        parity_figure(fits, o)
    summary["gp_uncertainty"] = gp_uncertainty(fits)
    summary["gp_length_scales"] = {f"{s}/{o}": dict(zip(input_names(s),
                                   fits[(s, o, "gp")]["info"]["length_scales"]))
                                   for s in SHAPERS for o in OUTPUTS}
    summary["selection"] = {f"{s}/{o}/{f}": {k: v for k, v in fits[(s, o, f)]["info"].items()
                                             if k != "length_scales"}
                            for s in SHAPERS for o in OUTPUTS for f in FAMILIES}
    lc.to_csv(RES / "learning_curves.csv", index=False)
    ex = extrapolation(df)
    ex.to_csv(RES / "extrapolation.csv", index=False)
    print(f"  extrapolation done ({time.perf_counter() - t0:.0f} s)")
    sa = speed_accuracy(df, lc, sweep_models, fits, config.vehicle.mass, noise)
    sa.to_csv(RES / "speed_accuracy.csv", index=False)
    op = choose_operating_point(sa)
    summary["operating_point"] = op
    pareto_figure(sa, op)
    # the deployed forecaster: the chosen family at the chosen N (the main fits, on every
    # training row, when N is the largest), with the calibrated noise term
    if op["n_train"] == max(N_SWEEP):
        models = {s: OutputModels(fits[(s, "peak", op["family"])]["model"],
                                  fits[(s, "delivery", op["family"])]["model"]) for s in SHAPERS}
    else:
        models = {s: OutputModels(sweep_models[(s, "peak", op["family"], op["n_train"])],
                                  sweep_models[(s, "delivery", op["family"], op["n_train"])])
                  for s in SHAPERS}
    fc = SurrogateForecaster(models, config.vehicle.mass, noise=noise,
                             meta={"family": op["family"], "n_train": op["n_train"],
                                   "noise": noise.to_dict() if noise is not None else None})
    summary["deployed_timing"] = time_forecaster(fc)
    fc.save(DATA / "forecaster.pkl")
    summary["runtime_s"] = time.perf_counter() - t0
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                      encoding="utf-8")
    print(table.to_string())
    print(json.dumps({k: summary[k] for k in ("operating_point", "deployed_timing")}, indent=2,
                     default=float))
    print(f"done in {summary['runtime_s'] / 60:.1f} min")


if __name__ == "__main__":
    import sys

    if "--noise-only" in sys.argv[1:]:
        refit_noise_only()
    elif "--figures-only" in sys.argv[1:]:
        figures_only()
    else:
        main()
