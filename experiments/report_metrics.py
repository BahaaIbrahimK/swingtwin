"""One accuracy table and one parity figure for every model of the twin.

Every model is scored with the same point and uncertainty metrics (bias, RMSE, MAE, maximum
absolute error, R^2 and the coverage of the twin's own interval) on data it was not fitted on:

    identification   payload mass and effective length, 20 independent noisy cases
                     (data/sim/identification_monte_carlo/cases.csv)
    reconstruction   the hidden swing angle reconstructed offline by the RTS smoother
                     (identification of data/sim/virtual_nudge_001, re-run in-process)
    live twin        the swing angle tracked live, row by row, on a flight it was not identified on
                     (the three noisy flights of tests/test_live_estimator.py, re-simulated)
    surrogate        the deployed Gaussian processes and the tuned neural-network ensemble on the
                     420 held-out test flights (docs/surrogate/benchmark/test_predictions.csv)

Outputs (nothing is written into data/):
    <report>/figures/fig_accuracy_summary.pdf + .png
    <report>/figures/tab_accuracy_summary.tex
    <report>/figures/data/accuracy_summary.json

Run from the repository root:
    .venv/Scripts/python experiments/report_metrics.py
    .venv/Scripts/python experiments/report_metrics.py --skip-live   # without the ~40 s re-simulation
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_style import COLORS, FULL, OUT, apply, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (report_style selected the Agg backend)

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "data" / "sim"
MC_CASES = SIM / "identification_monte_carlo" / "cases.csv"
TEST_PRED = REPO / "docs" / "surrogate" / "benchmark" / "test_predictions.csv"
Z95 = 1.959963984540054  # two-sided 95 % normal quantile (the identification's intervals)


# ====================================================================== metrics
def point_metrics(y, y_hat, sd=None, k: float = 2.0) -> dict:
    """Bias, RMSE, MAE, max |error| and R^2 of y_hat against y; with sd, the share of cases with
    |error| <= k*sd. R^2 is NaN when y does not vary (one true value for every case)."""
    y = np.asarray(y, float)
    y_hat = np.asarray(y_hat, float)
    e = y_hat - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out = {"n": int(len(y)), "bias": float(e.mean()), "rmse": float(np.sqrt(np.mean(e ** 2))),
           "mae": float(np.mean(np.abs(e))), "max_abs": float(np.max(np.abs(e))),
           "r2": float(1.0 - np.sum(e ** 2) / ss_tot) if ss_tot > 1e-12 * max(1.0, len(y)) else math.nan}
    if sd is not None:
        out["coverage"] = float(np.mean(np.abs(e) <= k * np.asarray(sd, float)))
        out["k"] = k
    return out


# ====================================================================== data
def identification_rows(path: Path = MC_CASES) -> list[dict]:
    """Mass (g) and effective length (% of the true length) over the 20 Monte Carlo cases.
    Coverage is that of the stored 95 % intervals (the cases' own covered_95 flags)."""
    c = pd.read_csv(path)
    rows = []
    m_true = c.mass_g - c.mass_error_g
    m = point_metrics(m_true, c.mass_g)
    m.update(coverage=float(c.mass_covered_95.mean()), k=Z95)
    rows.append({"model": "identification", "quantity": "payload mass", "unit": "g", **m,
                 "data": "20 independent noisy flights"})
    l_true = c.length_m / (1.0 + c.length_error_pct / 100.0)
    lm = point_metrics(np.zeros(len(c)), c.length_error_pct)  # error in % of the true length
    lm.update(coverage=float(c.length_covered_95.mean()), k=Z95, r2=math.nan)
    rows.append({"model": "identification", "quantity": "effective length", "unit": "%", **lm,
                 "data": "20 independent noisy flights", "true_length_m": float(l_true.mean())})
    return rows


def _swing_pairs(index, est_x, est_y, sd_x, sd_y, truth: pd.DataFrame):
    """Both horizontal axes pooled, in degrees: (truth, estimate, sigma)."""
    ys, yh, sd = [], [], []
    for ax, est, s in (("x", est_x, sd_x), ("y", est_y, sd_y)):
        th = np.interp(index, truth.index, truth[f"theta_{ax}"])
        ys.append(np.degrees(th))
        yh.append(np.degrees(np.asarray(est, float)))
        sd.append(np.degrees(np.asarray(s, float)))
    return np.concatenate(ys), np.concatenate(yh), np.concatenate(sd)


def reconstruction_pairs() -> dict:
    """The offline RTS reconstruction of the identification flight against the hidden truth
    (the same flight and error definition as fig_identification_example)."""
    import report_figures_twin as rft

    result, meta, truth, _ = rft.identify_virtual()
    rec = result.reconstruction
    y, yh, sd = _swing_pairs(rec.index.to_numpy(), rec.theta_x, rec.theta_y,
                             rec.theta_x_std, rec.theta_y_std, truth)
    return {"y": y, "y_hat": yh, "sd": sd}


def live_pairs(workers: int = 2) -> dict:
    """The live estimator on the tracking flight, graded on the active span after its 1 s
    start-up (the same span as live_metrics / tests/test_live_estimator.py)."""
    import report_figures_twin as rft

    run = rft.live_twin_run(workers)
    df, truth = run["estimates"], run["truth"]
    act = df[df.active & df.theta_x.notna()]
    act = act[act.index >= act.index[0] + 1.0]
    y, yh, sd = _swing_pairs(act.index.to_numpy(), act.theta_x, act.theta_y,
                             act.sigma_x, act.sigma_y, truth)
    return {"y": y, "y_hat": yh, "sd": sd}


def surrogate_pairs(path: Path = TEST_PRED) -> dict:
    """Held-out test flights (all three shapers pooled) for the deployed GP and the tuned NN."""
    p = pd.read_csv(path)
    out = {}
    for fam in ("deployed_gp", "nn"):
        for output in ("peak", "delivery"):
            s = p[(p.family == fam) & (p.output == output)]
            out[(fam, output)] = {"y": s.y.to_numpy(), "y_hat": s.mu.to_numpy(),
                                  "sd": s.sd.to_numpy(), "shaper": s.shaper.to_numpy()}
    return out


def collect(skip_live: bool = False, workers: int = 2) -> dict:
    rows = identification_rows()
    pairs = {"reconstruction": reconstruction_pairs()}
    rows.append({"model": "swing reconstruction (offline)", "quantity": "swing angle", "unit": "deg",
                 **point_metrics(**pairs["reconstruction"]),
                 "data": "every 10 ms sample of one identification flight, both axes"})
    if not skip_live:
        pairs["live"] = live_pairs(workers)
        rows.append({"model": "live twin", "quantity": "swing angle", "unit": "deg",
                     **point_metrics(**pairs["live"]),
                     "data": "every 10 ms sample of an unseen flight, both axes"})
    sur = surrogate_pairs()
    names = {"deployed_gp": "GP surrogate (deployed)", "nn": "NN ensemble (benchmark)"}
    for (fam, output), d in sur.items():
        rows.append({"model": names[fam],
                     "quantity": "peak swing" if output == "peak" else "delivery time",
                     "unit": "deg" if output == "peak" else "s",
                     **point_metrics(d["y"], d["y_hat"], d["sd"]),
                     "data": "420 held-out test flights (plain, ZV, ZVD pooled)"})
        pairs[(fam, output)] = d
    return {"rows": rows, "pairs": pairs}


# ====================================================================== table
def _num(v, nd):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v:+.{nd}f}" if nd < 0 else f"{v:.{nd}f}"


def write_table(rows: list[dict], path: Path | None = None) -> Path:
    path = path or OUT / "tab_accuracy_summary.tex"
    unit_tex = {"g": "g", "%": "\\%", "deg": "$^\\circ$", "s": "s"}
    lines = ["% generated by experiments/report_metrics.py -- do not edit",
             "\\begin{tabular}{@{}llrrrrrrl@{}}", "\\toprule",
             "Model & Quantity (unit) & $n$ & Bias & RMSE & MAE & MaxAE & $R^2$ & Coverage \\\\",
             "\\midrule"]
    for r in rows:
        nd = 2
        cov = r.get("coverage")
        nominal = "95\\,\\%" if abs(r.get("k", 2.0) - Z95) < 1e-6 else "$\\pm2\\sigma$"
        cov_s = "--" if cov is None else f"{100 * cov:.1f}\\,\\% ({nominal})"
        bias = f"{r['bias']:+.{nd}f}"
        if float(bias) == 0.0:
            bias = f"{0.0:.{nd}f}"
        bias = bias.replace("-", "$-$")
        lines.append(" & ".join([
            r["model"][0].upper() + r["model"][1:], f"{r['quantity']} ({unit_tex[r['unit']]})", f"{r['n']:,}".replace(",", "{,}"),
            bias, f"{r['rmse']:.{nd}f}", f"{r['mae']:.{nd}f}", f"{r['max_abs']:.{nd}f}",
            _num(r["r2"], 3), cov_s]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ====================================================================== figure
def _parity(ax, y, y_hat, unit, title, color, m, max_points=6000, seed=0):
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    if len(y) > max_points:  # thin dense time series for a readable, light vector file
        idx = np.random.default_rng(seed).choice(len(y), max_points, replace=False)
        y, y_hat = y[idx], y_hat[idx]
    lo = float(min(y.min(), y_hat.min()))
    hi = float(max(y.max(), y_hat.max()))
    pad = 0.04 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], color=COLORS["truth"], lw=0.8, ls="--", zorder=1)
    ax.scatter(y, y_hat, s=4, color=color, alpha=0.35, linewidths=0, zorder=2, rasterized=True)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"true value ({unit})")
    ax.set_ylabel(f"twin ({unit})")
    ax.set_title(title, loc="left", fontsize=8.5)
    txt = (f"RMSE {m['rmse']:.2f} {unit}\nMAE {m['mae']:.2f} {unit}\n"
           f"MaxAE {m['max_abs']:.2f} {unit}\n$R^2$ {m['r2']:.3f}\n"
           f"$\\pm2\\sigma$ {100 * m['coverage']:.1f} %")
    ax.text(0.97, 0.04, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=7.5,
            bbox={"facecolor": "white", "edgecolor": COLORS["light"], "boxstyle": "round,pad=0.3"})


def fig_accuracy_summary(data: dict) -> dict:
    apply()
    pairs = data["pairs"]
    panels = [("reconstruction", "Swing angle, offline reconstruction", "°", COLORS["twin"])]
    if "live" in pairs:
        panels.append(("live", "Swing angle, live twin (unseen flight)", "°", COLORS["teal"]))
    panels += [(("deployed_gp", "peak"), "Peak swing, GP surrogate (test set)", "°", COLORS["green"]),
               (("deployed_gp", "delivery"), "Delivery time, GP surrogate (test set)", "s", COLORS["orange"])]
    n = len(panels)
    rows = 1 if n <= 2 else 2
    fig, axes = plt.subplots(rows, int(np.ceil(n / rows)), figsize=(FULL * 0.86, 2.95 * rows))
    axes = np.atleast_1d(axes).ravel()
    summary = {}
    for k, (ax, (key, title, unit, color)) in enumerate(zip(axes, panels)):
        d = pairs[key]
        m = point_metrics(d["y"], d["y_hat"], d["sd"])
        _parity(ax, d["y"], d["y_hat"], unit, f"({'abcd'[k]}) {title}", color, m, seed=k)
        summary[str(key)] = m
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, "fig_accuracy_summary")
    return summary


# ====================================================================== main
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-live", action="store_true", help="skip the live-twin re-simulation")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    data = collect(args.skip_live, args.workers)
    tab = write_table(data["rows"])
    fig = fig_accuracy_summary(data)
    out = OUT / "data" / "accuracy_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable({"rows": data["rows"], "figure": fig}), indent=2), encoding="utf-8")
    for r in data["rows"]:
        print(f"{r['model']:32s} {r['quantity']:17s} n={r['n']:6d} bias={r['bias']:+.3f} "
              f"rmse={r['rmse']:.3f} mae={r['mae']:.3f} max={r['max_abs']:.3f} "
              f"r2={r['r2']:.4f} cov={r.get('coverage', float('nan')):.3f}")
    print(f"wrote {tab}\nwrote {out}")


if __name__ == "__main__":
    main()
