"""Validate the deployed SurrogateForecaster against exact simulation on held-out (route, belief)
scenarios (twin_core/surrogate/validation_cases.py), with the *same* belief samples.

    .venv/Scripts/python experiments/surrogate_validate.py

Needs data/sim/surrogate/{forecaster.pkl, validation.parquet}. Writes
docs/surrogate/results/validation.csv, validation_summary.json and figures fig10-fig11.

What is compared, per scenario (decision-level quantities, as the decision layer uses them):
P(peak > 15 deg), the 50 % and 95 % peak-swing quantiles, the 50 % and 90 % delivery-time
quantiles (horizon 6 s after the route, as simulate_outcome's default), and a GO / NO-GO verdict
(GO if P(peak > 15 deg) <= 10 %). The surrogate's forecast is its full predictive mixture
(model uncertainty, plus the sensor-noise term for the noisy scenarios), estimated with
DRAWS draws per belief sample. Per-sample errors of the surrogate mean are reported too.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from twin_core.decision.simulate import SETTLE_S  # noqa: E402
from twin_core.surrogate.dataset import rotate_route  # noqa: E402
from twin_core.surrogate.forecaster import OutOfDomainWarning, SurrogateForecaster  # noqa: E402
from twin_core.surrogate.validation_cases import validation_scenarios  # noqa: E402

# ----------------------------------------------------------------------------- configuration
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "sim" / "surrogate"
DOCS = REPO / "docs" / "surrogate"
FIG, RES = DOCS / "figures", DOCS / "results"
SEED = 7
DRAWS = 100  # predictive draws per belief sample (model uncertainty and noise)
SWING_LIMIT_DEG = 15.0
GO_MAX_P_EXCEED = 0.10
HORIZON_S = SETTLE_S  # 6 s: the decision layer's forecast horizon
# ---------------------------------------------------------------------------------------------

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9893", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def quantile_inf(x, q):
    """Quantile that returns an actual sample (so 'did not deliver' = inf propagates)."""
    return float(np.quantile(np.asarray(x, float), q, method="inverted_cdf"))


def scenario_rows(fc_clean, fc_noisy, val: pd.DataFrame, rng) -> tuple[list[dict], dict]:
    rows, curves = [], {}
    for sc in validation_scenarios():
        g = val[val.scenario == sc["name"]].copy()
        g["k"] = g.case_id.str.rsplit("-", n=1).str[1].astype(int)
        g = g.sort_values("k")
        samples = g[["mass_kg", "length_m", "damping_per_s"]].to_numpy()
        route = rotate_route(sc["route"], float(sc.get("direction_rad", 0.0)))
        noisy = sc.get("noise", "none") != "none"
        fc = fc_noisy if noisy else fc_clean
        # surrogate mean (no draws) for per-sample errors
        mean_fc = SurrogateForecaster(fc.models, fc.vehicle_mass, noise=None, horizon_s=HORIZON_S,
                                      model_uncertainty=False)
        m = mean_fc.forecast_samples([route], samples, rng)[0]
        # full predictive mixture (out-of-domain samples were already counted by the mean call)
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OutOfDomainWarning)
            draws = [fc.forecast_samples([route], samples, rng)[0] for _ in range(DRAWS)]
        t_sur = (time.perf_counter() - t) / DRAWS
        pk = np.concatenate([d.peak_swing_deg for d in draws])
        dl = np.concatenate([d.delivery_time_s for d in draws])
        ex_pk = g.peak_swing_deg.to_numpy()
        ex_dl = g.delivery_time_s.to_numpy()
        if not noisy:  # data were flown with an 8 s hold: apply the 6 s horizon of the forecast
            ex_dl = np.where(ex_dl > route.total_duration + HORIZON_S, np.inf, ex_dl)
        n = len(g)
        p_ex, p_su = float(np.mean(ex_pk > SWING_LIMIT_DEG)), float(np.mean(pk > SWING_LIMIT_DEG))
        fin = np.isfinite(ex_dl) & np.isfinite(m.delivery_time_s)
        rows.append({
            "scenario": sc["name"], "shaper": route.shaper, "distance_m": route.distance,
            "move_time_s": route.duration, "noise": sc.get("noise", "none"), "n": n,
            "ood_fraction": float(m.out_of_domain.mean()),
            "p_exceed_exact": p_ex, "p_exceed_surrogate": p_su,
            "p_exceed_mc_se": math.sqrt(max(p_ex * (1 - p_ex), 1.0 / n) / n),
            "p50_exact": float(np.quantile(ex_pk, 0.5)), "p50_surrogate": float(np.quantile(pk, 0.5)),
            "p95_exact": float(np.quantile(ex_pk, 0.95)), "p95_surrogate": float(np.quantile(pk, 0.95)),
            "deliv_p50_exact": quantile_inf(ex_dl, 0.5), "deliv_p50_surrogate": quantile_inf(dl, 0.5),
            "deliv_p90_exact": quantile_inf(ex_dl, 0.9), "deliv_p90_surrogate": quantile_inf(dl, 0.9),
            "deliv_inf_exact": float(np.mean(~np.isfinite(ex_dl))),
            "deliv_inf_surrogate": float(np.mean(~np.isfinite(dl))),
            "go_exact": p_ex <= GO_MAX_P_EXCEED, "go_surrogate": p_su <= GO_MAX_P_EXCEED,
            "peak_rmse_mean": float(np.sqrt(np.mean((m.peak_swing_deg - ex_pk) ** 2))) if not noisy else math.nan,
            "peak_maxae_mean": float(np.max(np.abs(m.peak_swing_deg - ex_pk))) if not noisy else math.nan,
            "deliv_rmse_mean": float(np.sqrt(np.mean((m.delivery_time_s[fin] - ex_dl[fin]) ** 2)))
            if fin.any() and not noisy else math.nan,
            "exact_wall_s": float(g.wall_s.sum()), "surrogate_s": t_sur,
        })
        curves[sc["name"]] = (ex_pk, pk, noisy)
    return rows, curves


def ecdf_figure(curves):
    names = list(curves)
    cols = 4
    rows_ = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(11, 2.5 * rows_), squeeze=False)
    for ax, name in zip(axes.flat, names):
        ex, su, noisy = curves[name]
        for x, c, lab in ((np.sort(ex), "#0b0b0b", "exact simulation"),
                          (np.sort(su), "#1baf7a", "surrogate forecast")):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, lw=1.6, label=lab)
        ax.axvline(SWING_LIMIT_DEG, color="#e34948", lw=1, ls="--")
        ax.set_title(name + (" (noise)" if noisy else ""), fontsize=8)
        ax.set(xlabel="peak swing (deg)", ylabel="cumulative fraction")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    spare = axes.flat[len(names)] if len(names) < axes.size else axes.flat[0]
    spare.legend(handles + [plt.Line2D([], [], color="#e34948", lw=1, ls="--")],
                 labels + ["15° swing limit"], loc="center", fontsize=9)
    fig.suptitle("Held-out scenarios: distribution of the peak swing under the belief "
                 "(dashed: 15° limit)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_validation_ecdf.png", bbox_inches="tight")
    plt.close(fig)


def summary_figure(df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    pairs = (("p_exceed_exact", "p_exceed_surrogate", "P(peak > 15°)"),
             ("p95_exact", "p95_surrogate", "95 % peak swing (deg)"),
             ("deliv_p90_exact", "deliv_p90_surrogate", "90 % delivery time (s)"))
    for ax, (a, b, lab) in zip(axes, pairs):
        d = df[np.isfinite(df[a]) & np.isfinite(df[b])]
        noisy = d.noise != "none"
        lo, hi = min(d[a].min(), d[b].min()), max(d[a].max(), d[b].max())
        ax.plot([lo, hi], [lo, hi], color="#9a9893", lw=1)
        ax.scatter(d[a][~noisy], d[b][~noisy], s=28, color="#1baf7a", label="noise-free",
                   edgecolors="white", linewidths=0.5)
        ax.scatter(d[a][noisy], d[b][noisy], s=28, color="#eb6834", marker="s",
                   label="with sensor noise", edgecolors="white", linewidths=0.5)
        if a == "p_exceed_exact":
            ax.errorbar(d[a], d[b], xerr=2 * d.p_exceed_mc_se, fmt="none", ecolor="#c3c2b7",
                        lw=1, zorder=0)
        ax.set(xlabel=f"exact simulation: {lab}", ylabel=f"surrogate: {lab}")
    axes[0].legend(fontsize=7)
    fig.suptitle("Decision-level agreement on the held-out scenarios (bars: ±2 Monte Carlo "
                 "standard errors of the 40-sample exact forecast)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_validation_summary.png", bbox_inches="tight")
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    val = pd.read_parquet(DATA / "validation.parquet")
    fc_noisy = SurrogateForecaster.load(DATA / "forecaster.pkl", horizon_s=HORIZON_S)
    fc_clean = SurrogateForecaster.load(DATA / "forecaster.pkl", horizon_s=HORIZON_S, noise=None)
    if fc_noisy.noise is None:
        raise RuntimeError("the saved forecaster has no noise term: run the noise stage first")
    rows, curves = scenario_rows(fc_clean, fc_noisy, val, rng)
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "validation.csv", index=False)
    ecdf_figure(curves)
    summary_figure(df)
    clean = df[df.noise == "none"]
    summary = {
        "scenarios": len(df), "samples_per_scenario": int(df.n.iloc[0]),
        "go_agreement": float(np.mean(df.go_exact == df.go_surrogate)),
        "p_exceed_abs_error_mean": float(np.mean(np.abs(df.p_exceed_exact - df.p_exceed_surrogate))),
        "p_exceed_abs_error_max": float(np.max(np.abs(df.p_exceed_exact - df.p_exceed_surrogate))),
        "p95_abs_error_mean_deg": float(np.mean(np.abs(df.p95_exact - df.p95_surrogate))),
        "p95_abs_error_max_deg": float(np.max(np.abs(df.p95_exact - df.p95_surrogate))),
        "peak_rmse_per_sample_noise_free_deg": float(np.sqrt(np.mean(clean.peak_rmse_mean ** 2))),
        "deliv_p90_abs_error_mean_s": float(np.nanmean(np.abs(
            (clean.deliv_p90_exact - clean.deliv_p90_surrogate).replace([np.inf, -np.inf], np.nan)))),
        "exact_wall_s_per_scenario_mean": float(df.exact_wall_s.mean()),
        "surrogate_s_per_scenario_mean": float(df.surrogate_s.mean()),
    }
    (RES / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["exact_wall_s"]).round(3).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
