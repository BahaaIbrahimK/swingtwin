"""Trade study (AE 541 "Final" deliverable): what the twin changes, at equal safety.

For each delivery (a straight move at 1 m height) and payload (mass, string length), compare at
the same safety level (P(peak swing <= 15 deg) >= 0.95, |a_cmd| <= 2 m/s^2):

  (a) the status quo: one fixed conservative duration for every payload (unshaped), the shortest
      one that keeps the worst payload of the envelope safe;
  (b) the twin's best unshaped duration for this payload;
  (c) ZV and (d) ZVD shaping designed from the twin's closed-loop swing mode;
  (c') ZV and (d') ZVD designed from the twin's identified payload in sqrt(g (1 + mu) / L);
  (e) ZV designed with a ruler and the textbook sqrt(g / L) (no twin).

The twin's belief is centred on the true payload with the Step 4 identification accuracy
(mass 1 sigma 0.3 g, length 1 %, damping 27 %). Forecasts: ``SimulationForecaster`` with the
assumed in-flight sensor noise (swing) and noise-free runs of the same samples (delivery time),
``decide`` with the noise-free nominal screen, exact early rejection (a candidate stops being
flown once a third exceedance in 40 samples rules it out) and an independent confirmation of
every candidate that passes (100 new samples; the reported P(exceed) is this unbiased estimate,
because picking the fastest route whose 40-sample estimate is <= 5 % favours lucky estimates,
as the closed-loop validation showed). (b)-(e) get this Monte Carlo for the payloads that pass
the thrust margin; (c') and (d'), and every strategy of a NO-GO payload, get the noise-free
analysis only. Payloads above the thrust margin are NO-GO; their
swing analysis is still reported (marked), never as a flown route.

Outputs: ``data/sim/decision_trade_study/`` (per-case JSON + candidate CSVs, resumable),
``docs/decision/trade_study_results.csv``, ``docs/decision/trade_study_tables.md`` and the
figures ``docs/decision/fig_*.png``.

    .venv/Scripts/python experiments/decision_trade_study.py            # full study (~4 h on 4 cores)
    .venv/Scripts/python experiments/decision_trade_study.py --quick    # smoke test (~3 min)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.decision.api import PayloadBelief
from twin_core.decision.decide import CONFIDENCE, CONFIRM_SEED_OFFSET, SWING_LIMIT_DEG, A_MAX, \
    N_MIN, decide, mean_belief, thrust_margin
from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RouteSpec
from twin_core.decision.shaping import design_shaper, ruler_design
from twin_core.models.params import load_config
from twin_core.sensors.models import NOISE_PRESETS

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "cf21bl_swingtwin.yaml"
OUT = ROOT / "data" / "sim" / "decision_trade_study"
DOCS = ROOT / "docs" / "decision"

MASS_STD = 0.0003  # kg (Step 4: 11.95 +- 0.31 g)
LENGTH_REL_STD = 0.01  # (Step 4: 0.95 % RMS error)
DAMPING_REL_STD = 0.27  # (Step 4: +- 27 %)
GRID = tuple(np.round(np.arange(0.75, 4.01, 0.25), 2))  # x sqrt(D / 1 m)
SEED = 2026
HEIGHT = 1.0

STRATEGIES = {  # key -> (label, shaper, design method, Monte Carlo with noise?)
    "unshaped": ("(b) twin, best unshaped duration", "none", None, True),
    "zv_cl": ("(c) twin ZV, closed-loop mode", "zv", "closed_loop", True),
    "zvd_cl": ("(d) twin ZVD, closed-loop mode", "zvd", "closed_loop", True),
    "zv_formula": ("(c') twin ZV, sqrt(g(1+mu)/L)", "zv", "free_support", False),
    "zvd_formula": ("(d') twin ZVD, sqrt(g(1+mu)/L)", "zvd", "free_support", False),
    "zv_ruler": ("(e) ZV, ruler + sqrt(g/L)", "zv", "ruler", True),
}
FIXED = "(a) fixed conservative duration (status quo)"


def case_id(m, L, D):
    return f"m{1e3 * m:g}g_L{L:g}m_D{D:g}m"


def belief_for(config, m, L) -> PayloadBelief:
    b = config.payload.pivot_damping / (m * L**2)  # the hook friction c is fixed; b = c / (m L^2)
    return PayloadBelief(m, MASS_STD, L, LENGTH_REL_STD * L, b, DAMPING_REL_STD * b)


class ScreenCache:
    """Noise-free outcome at the belief mean, computed for all candidates in one batch."""

    def __init__(self, forecaster: SimulationForecaster):
        self.f, self.cache = forecaster, {}

    def prime(self, routes, belief):
        todo = [r for r in routes if r not in self.cache]
        for r, fc in zip(todo, self.f.forecast_many(todo, mean_belief(belief), 1, SEED)):
            self.cache[r] = fc

    def forecast(self, route, belief, n_samples, rng):
        if route not in self.cache:
            self.prime([route], belief)
        return self.cache[route]


def _residual(fc):
    r = getattr(fc, "residual_swing_deg", None)
    return float(np.mean(r)) if r is not None and len(r) else math.nan


def run_case(config, m, L, D, full, clean, n_samples, grid, confirm) -> dict:
    cid = case_id(m, L, D)
    belief = belief_for(config, m, L)
    m_q = config.vehicle.mass
    start, goal = (0.0, 0.0, HEIGHT), (D, 0.0, HEIGHT)
    durations = tuple(float(x) for x in np.round(np.sqrt(D) * np.asarray(grid), 3))
    designs = {"closed_loop": design_shaper("closed_loop", belief, config=config),
               "free_support": design_shaper("free_support", belief, vehicle_mass=m_q),
               "ruler": ruler_design(L)}
    cache = ScreenCache(clean)
    routes = []
    for _, shaper, method, _ in STRATEGIES.values():
        d = designs.get(method)
        for T in durations:
            r = RouteSpec(start, goal, T, shaper, d.omega_n if d else None, d.zeta if d else 0.0)
            if peak_acceleration(r) <= A_MAX + 1e-9:
                routes.append(r)
    cache.prime(routes, belief)
    tm = thrust_margin(m_q, belief)
    rows, cands = [], []
    for key, (label, shaper, method, mc) in STRATEGIES.items():
        # noise-free-only strategies (and NO-GO payloads): the screen cache is the forecaster
        # (one nominal sample at the belief mean, no noise): "p_exceed" 0 or 1, nominal delivery
        mc = mc and tm.ok
        dec = decide(belief, start, goal, full if mc else cache, vehicle_mass=m_q,
                     durations=durations, shapers=(shaper,), design=designs.get(method),
                     n_samples=n_samples if mc else 1, seed=SEED, screen=cache,
                     confirm_samples=confirm if mc else None)
        table = dec.table()
        table["residual_swing_deg"] = [_residual(c.forecast) if c.evaluated else math.nan
                                       for c in dec.candidates]
        table["stopped_early"] = [bool(getattr(c.forecast, "stopped_early", False))
                                  if c.evaluated else False for c in dec.candidates]
        table["monte_carlo"] = mc
        table["nominal_residual_deg"] = [_residual(cache.cache[c.route])
                                         if c.route in cache.cache else math.nan
                                         for c in dec.candidates]
        table.insert(0, "strategy", key)
        table.insert(0, "case", cid)
        cands.append(table)
        b = dec.best
        nominal = table[table.accel_ok & (table.nominal_peak_swing_deg <= SWING_LIMIT_DEG)]
        nom = nominal.loc[nominal.nominal_delivery_s.idxmin()] if len(nominal) else None
        rows.append({
            "case": cid, "mass_g": 1e3 * m, "length_m": L, "distance_m": D, "strategy": key,
            "label": label, "go": dec.go, "thrust_to_weight": tm.thrust_to_weight,
            "design_method": method, "design_omega": designs[method].omega_n if method else None,
            "design_zeta": designs[method].zeta if method else None,
            "duration_s": b.route.duration if b else math.nan,
            "total_duration_s": b.route.total_duration if b else math.nan,
            "peak_accel_mps2": b.peak_accel_mps2 if b else math.nan,
            "p_exceed": (b.confirm_p_exceed if math.isfinite(b.confirm_p_exceed) else b.p_exceed)
            if b else math.nan,
            "p_exceed_selection": b.p_exceed if b else math.nan,
            "swing_p50_deg": b.swing_p50_deg if b else math.nan,
            "swing_p95_deg": (b.confirm_swing_p95_deg if math.isfinite(b.confirm_swing_p95_deg)
                              else b.swing_p95_deg) if b else math.nan,
            "expected_delivery_s": b.expected_delivery_s if b else math.nan,
            "p95_delivery_s": b.p95_delivery_s if b else math.nan,
            "residual_swing_deg": _residual(b.forecast) if b else math.nan,
            "monte_carlo": mc,
            "n_forecast": int(table.evaluated.sum()),
            "nominal_duration_s": float(nom.duration_s) if nom is not None else math.nan,
            "nominal_delivery_s": float(nom.nominal_delivery_s) if nom is not None else math.nan,
            "nominal_peak_swing_deg": float(nom.nominal_peak_swing_deg) if nom is not None
            else math.nan,
            "nominal_residual_deg": float(nom.nominal_residual_deg) if nom is not None
            else math.nan,
        })
    return {"case": cid, "mass": m, "length": L, "distance": D,
            "thrust": {"thrust_to_weight": tm.thrust_to_weight, "ok": tm.ok,
                       "reason": tm.reason()},
            "designs": {k: v.as_dict() for k, v in designs.items()},
            "rows": rows, "candidates": pd.concat(cands, ignore_index=True)}


# ====================================================================== fixed limit (a)
def unshaped_mc(case, T, cands, full, config, n_samples, extra, confirm=None):
    """MC forecast numbers for the unshaped move of duration T: the selection forecast (from the
    case's candidate table when it was forecast, otherwise now), or with ``confirm`` the
    independent confirmation forecast (``confirm`` samples, another seed). Remembered in
    ``extra``."""
    kind = "confirm" if confirm else "select"
    key = f"{case['case']}|{round(T, 3)}|{kind}"
    if key in extra:
        return extra[key]
    row = cands[(cands.case == case["case"]) & (cands.strategy == "unshaped")
                & np.isclose(cands.duration_s, T) & cands.evaluated & cands.monte_carlo]
    if confirm:
        belief = belief_for(config, case["mass"], case["length"])
        route = RouteSpec((0, 0, HEIGHT), (case["distance"], 0, HEIGHT), T)
        fc = full.forecast(route, belief, confirm,
                           np.random.default_rng(SEED + CONFIRM_SEED_OFFSET))
        res = {"p_exceed": fc.p_exceed(SWING_LIMIT_DEG), "swing_p95_deg": fc.swing_quantile(0.95),
               "stopped_early": bool(fc.stopped_early)}
    elif len(row):
        r = row.iloc[0]
        res = {k: float(r[k]) for k in ("p_exceed", "swing_p95_deg", "expected_delivery_s",
                                        "p95_delivery_s", "residual_swing_deg",
                                        "nominal_peak_swing_deg", "nominal_delivery_s")}
    else:
        belief = belief_for(config, case["mass"], case["length"])
        route = RouteSpec((0, 0, HEIGHT), (case["distance"], 0, HEIGHT), T)
        fc = full.forecast(route, belief, n_samples, np.random.default_rng(SEED))
        d = np.asarray(fc.delivery_time_s)
        res = {"p_exceed": fc.p_exceed(SWING_LIMIT_DEG), "swing_p95_deg": fc.swing_quantile(0.95),
               "expected_delivery_s": float(d.mean()) if np.all(np.isfinite(d)) else math.inf,
               "p95_delivery_s": fc.delivery_quantile(0.95),
               "residual_swing_deg": _residual(fc),
               "nominal_peak_swing_deg": math.nan, "nominal_delivery_s": math.nan}
    extra[key] = res
    return res


def fixed_limit(cases, cands, full, config, n_samples, extra, grid, noisy=True, confirm=None):
    """Shortest grid duration (at D = 1 m) that is safe for every case in ``cases`` (noisy:
    the selection forecast passes for all, then the independent confirmation passes for all)."""
    for g in grid:
        ok = True
        for c in cases:
            T = round(float(g) * math.sqrt(c["distance"]), 3)
            if peak_acceleration(RouteSpec((0, 0, 1), (c["distance"], 0, 1), T)) > A_MAX + 1e-9:
                ok = False
                break
            if noisy:
                r = unshaped_mc(c, T, cands, full, config, n_samples, extra)
                if not r["p_exceed"] <= 1 - CONFIDENCE + 1e-12:
                    ok = False
                    break
            else:
                row = cands[(cands.case == c["case"]) & (cands.strategy == "unshaped")
                            & np.isclose(cands.duration_s, T)]
                if not len(row) or not row.iloc[0].nominal_peak_swing_deg <= SWING_LIMIT_DEG:
                    ok = False
                    break
        if ok and noisy and confirm:
            for c in cases:
                T = round(float(g) * math.sqrt(c["distance"]), 3)
                r = unshaped_mc(c, T, cands, full, config, n_samples, extra, confirm)
                if not r["p_exceed"] <= 1 - CONFIDENCE + 1e-12:
                    ok = False
                    break
        if ok:
            return float(g)
    return math.nan


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--n-samples", type=int, default=40)
    ap.add_argument("--delivery-samples", type=int, default=8)
    ap.add_argument("--confirm-samples", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--position-noise-scale", type=float, default=1.0,
                    help="sensitivity: scale the position- and velocity-estimate noise of the "
                         "assumed in-flight preset (e.g. 0.5); writes to <out>_noise<scale>")
    ap.add_argument("--only", nargs="*", default=None,
                    help="case ids to run (e.g. m6.5g_L0.3m_D1m); default all")
    args = ap.parse_args()

    config = load_config(CONFIG_PATH)
    if args.quick:
        masses, lengths, extra_d, n, grid = (0.0065,), (0.3,), (), 4, (1.5, 2.0, 2.5, 3.0)
        confirm = 8
        out = args.out.parent / (args.out.name + "_quick")
    else:
        masses, lengths, extra_d, n, grid = (0.004, 0.0065, 0.012), (0.2, 0.3, 0.4), \
            (0.5, 1.5), args.n_samples, GRID
        confirm = args.confirm_samples
        out = args.out
    noise = NOISE_PRESETS["assumed_inflight"]
    scale = args.position_noise_scale
    if scale != 1.0:
        noise = replace(noise, position_m=noise.position_m * scale,
                        velocity_mps=noise.velocity_mps * scale)
        out = out.parent / f"{out.name}_noise{scale:g}"
    (out / "cases").mkdir(parents=True, exist_ok=True)
    plan = [(m, L, 1.0) for m in masses for L in lengths] + [(0.0065, 0.3, D) for D in extra_d]
    if args.only:
        plan = [x for x in plan if case_id(*x) in set(args.only)]
    full = SimulationForecaster(config, noise, workers=args.workers,
                                delivery_samples=args.delivery_samples,
                                early_stop=(SWING_LIMIT_DEG, 1.0 - CONFIDENCE), batch=12)
    clean = SimulationForecaster(config, None, workers=args.workers)
    t0 = time.perf_counter()
    cases = []
    try:
        for m, L, D in plan:
            cid = case_id(m, L, D)
            jpath, cpath = out / "cases" / f"{cid}.json", out / "cases" / f"{cid}_candidates.csv"
            if jpath.exists() and cpath.exists():
                case = json.loads(jpath.read_text())
                case["candidates"] = pd.read_csv(cpath)
                print(f"[{time.perf_counter() - t0:7.0f} s] {cid}: loaded", flush=True)
            else:
                tc = time.perf_counter()
                case = run_case(config, m, L, D, full, clean, n, grid, confirm)
                case["candidates"].to_csv(cpath, index=False)
                jpath.write_text(json.dumps({k: v for k, v in case.items() if k != "candidates"},
                                            indent=2, default=float))
                print(f"[{time.perf_counter() - t0:7.0f} s] {cid}: done in "
                      f"{time.perf_counter() - tc:.0f} s ({full.runs + clean.runs} runs so far)",
                      flush=True)
            cases.append(case)

        cands = pd.concat([c["candidates"] for c in cases], ignore_index=True)
        extra_path = out / "extra_forecasts.json"
        extra = {}
        if extra_path.exists():
            extra = json.loads(extra_path.read_text())
        at_1m = [c for c in cases if c["distance"] == 1.0]
        envelopes = {"go": [c for c in at_1m if c["thrust"]["ok"]], "all": at_1m}
        limits = {}
        for name, env in envelopes.items():
            if not env:
                continue
            limits[name] = {  # noisy only where the Monte Carlo was run (GO payloads)
                "noisy": fixed_limit(env, cands, full, config, n, extra, grid, noisy=True,
                                     confirm=confirm) if name == "go" else math.nan,
                "nominal": fixed_limit(env, cands, full, config, n, extra, grid, noisy=False)}
        extra_path.write_text(json.dumps(extra, indent=2, default=float))
        # (a) rows: the status quo flown at the fixed duration (GO envelope for GO payloads,
        # whole envelope for the NO-GO ones), scaled sqrt(D) for the other distances
        rows = [r for c in cases for r in c["rows"]]
        for c in cases:
            env = "go" if c["thrust"]["ok"] and "go" in limits else "all"
            g, g_nom = limits[env]["noisy"], limits[env]["nominal"]
            T = round(g * math.sqrt(c["distance"]), 3) if math.isfinite(g) else math.nan
            T_nom = round(g_nom * math.sqrt(c["distance"]), 3) if math.isfinite(g_nom) else math.nan
            mc = unshaped_mc(c, T, cands, full, config, n, extra) if math.isfinite(T) else {}
            conf = unshaped_mc(c, T, cands, full, config, n, extra, confirm) \
                if math.isfinite(T) else {}
            nom = cands[(cands.case == c["case"]) & (cands.strategy == "unshaped")
                        & np.isclose(cands.duration_s, T_nom)]
            rows.append({
                "case": c["case"], "mass_g": 1e3 * c["mass"], "length_m": c["length"],
                "distance_m": c["distance"], "strategy": "fixed", "label": FIXED,
                "go": c["thrust"]["ok"], "thrust_to_weight": c["thrust"]["thrust_to_weight"],
                "design_method": f"envelope:{env}", "duration_s": T,
                "total_duration_s": T,
                "peak_accel_mps2": peak_acceleration(RouteSpec((0, 0, 1), (c["distance"], 0, 1),
                                                               T)) if math.isfinite(T) else math.nan,
                "p_exceed": conf.get("p_exceed", math.nan),
                "p_exceed_selection": mc.get("p_exceed", math.nan),
                "swing_p95_deg": conf.get("swing_p95_deg", math.nan),
                "monte_carlo": bool(math.isfinite(T)),
                "expected_delivery_s": mc.get("expected_delivery_s", math.nan),
                "p95_delivery_s": mc.get("p95_delivery_s", math.nan),
                "residual_swing_deg": mc.get("residual_swing_deg", math.nan),
                "nominal_duration_s": T_nom,
                "nominal_delivery_s": float(nom.iloc[0].nominal_delivery_s) if len(nom) else math.nan,
                "nominal_peak_swing_deg": float(nom.iloc[0].nominal_peak_swing_deg) if len(nom)
                else math.nan,
                "nominal_residual_deg": float(nom.iloc[0].nominal_residual_deg) if len(nom)
                else math.nan})
        extra_path.write_text(json.dumps(extra, indent=2, default=float))
    finally:
        full.close()
        clean.close()

    results = pd.DataFrame(rows)
    results.to_csv(out / "trade_study_results.csv", index=False)
    cands.to_csv(out / "all_candidates.csv", index=False)
    summary = {"limits_grid_at_1m_s": limits, "n_samples": n, "confirm_samples": confirm,
               "delivery_samples": args.delivery_samples, "noise": "assumed_inflight",
               "belief_sigma": {"mass_kg": MASS_STD, "length_rel": LENGTH_REL_STD,
                                "damping_rel": DAMPING_REL_STD},
               "seed": SEED, "runs": full.runs + clean.runs,
               "wall_s": time.perf_counter() - t0}
    summary["position_noise_scale"] = scale
    summary["noise_used"] = asdict(noise)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if not args.quick and scale == 1.0 and not args.only:
        DOCS.mkdir(parents=True, exist_ok=True)
        results.to_csv(DOCS / "trade_study_results.csv", index=False)
        write_tables(results, summary, DOCS / "trade_study_tables.md")
        make_figures(results, cands, DOCS)
    print(json.dumps(summary, indent=2, default=float))
    print(results[["case", "strategy", "go", "duration_s", "p_exceed", "swing_p95_deg",
                   "expected_delivery_s", "nominal_delivery_s"]].to_string())


# ====================================================================== report helpers
ORDER = ["fixed", "unshaped", "zv_cl", "zvd_cl", "zv_formula", "zvd_formula", "zv_ruler"]
SHORT = {"fixed": "(a) fixed", "unshaped": "(b) twin unshaped", "zv_cl": "(c) twin ZV",
         "zvd_cl": "(d) twin ZVD", "zv_formula": "(c') ZV formula", "zvd_formula": "(d') ZVD formula",
         "zv_ruler": "(e) ruler ZV"}


def _fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def write_tables(results: pd.DataFrame, summary: dict, path: Path) -> None:
    lines = ["# Trade study tables (generated by experiments/decision_trade_study.py)", "",
             f"Noise: assumed in-flight. Selection forecast: {summary['n_samples']} noisy samples "
             f"(swing) and {summary['delivery_samples']} paired noise-free samples (delivery); "
             f"P(>15°) is the independent confirmation estimate ({summary['confirm_samples']} "
             f"samples), with the selection estimate in parentheses. Rows marked 'noise-free "
             f"only' have no Monte Carlo (formula designs, NO-GO payloads). Fixed-duration "
             f"limits at 1 m: {json.dumps(summary['limits_grid_at_1m_s'])}.",
             ""]
    for cid, g in results.groupby("case", sort=False):
        r0 = g.iloc[0]
        # a row's "go" is the decision of that strategy, so the case verdict needs both reasons
        twin_go = g[g.strategy.isin(("unshaped", "zv_cl", "zvd_cl"))].go.astype(bool).any()
        verdict = ("NO-GO on thrust" if r0.thrust_to_weight < N_MIN
                   else "GO" if twin_go else "NO-GO: no admissible route")
        lines += [f"## {cid}: {r0.mass_g:g} g on {r0.length_m:g} m, {r0.distance_m:g} m move "
                  f"(T/W {r0.thrust_to_weight:.3f}, {verdict})", "",
                  "| Strategy | T (s) | P(>15°) | p95 swing (°) | E[delivery] (s) | p95 delivery (s) "
                  "| residual (°) | noise-free: T (s) / delivery (s) / peak (°) |",
                  "|---|---|---|---|---|---|---|---|"]
        g = g.set_index("strategy")
        for k in ORDER:
            if k not in g.index:
                continue
            r = g.loc[k]
            nominal = (f"{_fmt(r.nominal_duration_s)} / {_fmt(r.nominal_delivery_s)} / "
                       f"{_fmt(r.nominal_peak_swing_deg, 1)}")
            if not bool(r.get("monte_carlo", True)):
                lines.append(f"| {SHORT[k]} | noise-free only | – | – | – | – | – | {nominal} |")
                continue
            lines.append(f"| {SHORT[k]} | {_fmt(r.duration_s)} | {_fmt(r.p_exceed, 3)} "
                         f"({_fmt(r.get('p_exceed_selection', math.nan), 3)}) | "
                         f"{_fmt(r.swing_p95_deg, 1)} | {_fmt(r.expected_delivery_s)} | "
                         f"{_fmt(r.p95_delivery_s)} | {_fmt(r.residual_swing_deg, 1)} | "
                         f"{nominal} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


PALETTE = {"fixed": "#8a8986", "unshaped": "#2a78d6", "zv_cl": "#eb6834", "zvd_cl": "#1baf7a",
           "zv_ruler": "#eda100"}  # reference categorical slots 1-4 (validated) + neutral


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8986")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(results: pd.DataFrame, cands: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": "#0b0b0b",
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    keys = ["fixed", "unshaped", "zv_cl", "zvd_cl", "zv_ruler"]

    # 1. expected delivery time per payload (1 m), the payloads that pass the thrust margin
    one = results[(results.distance_m == 1.0) & results.go.astype(bool)]
    cases = list(dict.fromkeys(one.case))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.8 / len(keys)
    for i, k in enumerate(keys):
        sub = one[one.strategy == k].set_index("case").reindex(cases)
        x = np.arange(len(cases)) + (i - (len(keys) - 1) / 2) * width
        ax.bar(x, sub.expected_delivery_s, width * 0.92, color=PALETTE[k], label=SHORT[k],
               edgecolor="#fcfcfb", linewidth=1.0)
    labels = []
    for cid in cases:
        r = one[one.case == cid].iloc[0]
        labels.append(f"{r.mass_g:g} g, {r.length_m:g} m" + ("" if r.go else "\nNO-GO (thrust)"))
    ax.set_xticks(np.arange(len(cases)), labels, fontsize=8.5)
    ax.set_ylabel("Expected delivery time (s)")
    ax.set_title("1 m delivery at equal safety (P(peak swing ≤ 15°) ≥ 0.95, assumed sensor noise)",
                 loc="left")
    _style(ax)
    ax.legend(ncol=5, fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    fig.savefig(out / "fig_delivery_by_payload.png", dpi=160)
    plt.close(fig)

    # 2. noise-free frontier (peak swing vs delivery as the duration varies) + noisy p95 points
    show = [c for c in cases if c.startswith(("m6.5g_L0.3m", "m12g_L0.25m", "m12g_L0.4m",
                                              "m4g_L0.4m"))][:2] or cases[:2]
    fig, axes = plt.subplots(1, len(show), figsize=(5.2 * len(show), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cid in zip(axes, show):
        for k in ["unshaped", "zv_cl", "zvd_cl", "zv_ruler"]:
            sub = cands[(cands.case == cid) & (cands.strategy == k) & cands.accel_ok] \
                .sort_values("duration_s")
            ax.plot(sub.nominal_delivery_s, sub.nominal_peak_swing_deg, "-o", color=PALETTE[k],
                    lw=2, ms=4, label=SHORT[k] + " (noise-free)")
            ev = sub[sub.evaluated & ~sub.stopped_early]
            ax.plot(ev.nominal_delivery_s, ev.swing_p95_deg, "D", mfc="none", mec=PALETTE[k],
                    mew=1.5, ms=8, linestyle="none")
        ax.axhline(SWING_LIMIT_DEG, color="#52514e", lw=1, ls="--")
        ax.text(ax.get_xlim()[1], SWING_LIMIT_DEG, " 15° limit", va="bottom", ha="right",
                fontsize=8, color="#52514e")
        r = results[results.case == cid].iloc[0]
        ax.set_title(f"{r.mass_g:g} g on {r.length_m:g} m, 1 m move", loc="left")
        ax.set_xlabel("Delivery time (s)")
        _style(ax)
    axes[0].set_ylabel("Peak swing (°)")
    axes[-1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.text(0.01, 0.01, "Lines: noise-free twin at the belief mean, one point per move duration. "
             "Diamonds: p95 peak swing with the assumed sensor noise (fully forecast candidates).",
             fontsize=7.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_frontier.png", dpi=160)
    plt.close(fig)

    # 3. why the design source matters: noise-free residual swing of the same ZV move
    T_ref = 2.0
    all1 = results[results.distance_m == 1.0]
    cases = list(dict.fromkeys(all1.case))  # every payload (this figure is noise-free)
    labels = [f"{all1[all1.case == c].iloc[0].mass_g:g} g, {all1[all1.case == c].iloc[0].length_m:g} m"
              for c in cases]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    dkeys = [("zv_cl", "twin closed-loop mode"), ("zv_formula", "twin formula sqrt(g(1+μ)/L)"),
             ("zv_ruler", "ruler sqrt(g/L)")]
    colors = ["#eb6834", "#2a78d6", "#eda100"]
    width = 0.8 / len(dkeys)
    for i, ((k, lab), col) in enumerate(zip(dkeys, colors)):
        vals = []
        for cid in cases:
            sub = cands[(cands.case == cid) & (cands.strategy == k) & np.isclose(cands.duration_s,
                                                                                  T_ref)]
            vals.append(float(sub.iloc[0].nominal_residual_deg) if len(sub) else np.nan)
        x = np.arange(len(cases)) + (i - (len(dkeys) - 1) / 2) * width
        ax.bar(x, vals, width * 0.92, color=col, label=f"ZV from the {lab}", edgecolor="#fcfcfb")
    ax.set_xticks(np.arange(len(cases)), [l.replace("\n", " ") for l in labels], fontsize=8.5)
    ax.set_ylabel("Residual swing (°)")
    ax.set_title(f"Residual swing after a ZV-shaped 1 m move in {T_ref:g} s (noise-free twin, "
                 "0.5-2 s after the command ends)", loc="left")
    _style(ax)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_design_residual.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
