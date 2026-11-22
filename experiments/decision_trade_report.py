"""Headline numbers of the trade study, computed from its stored results (no simulation).

Reads ``data/sim/decision_trade_study*/`` (main study at the assumed noise and the sensitivity
runs written with ``--position-noise-scale``) and writes ``docs/decision/trade_study_headline.csv``
and ``docs/decision/trade_study_headline.md``: per payload and noise level, the fastest admissible
twin route, the status quo (fixed duration), the best unshaped route, the ruler ZV, and the
relative gains the proposal's success criterion asks for (>= 15 % faster at the same 15 deg limit,
or >= 50 % lower residual swing at equal or shorter delivery time).

    .venv/Scripts/python experiments/decision_trade_report.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from twin_core.decision.decide import N_MIN

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "decision"
TWIN = ("unshaped", "zv_cl", "zvd_cl")  # what the twin can choose from (its own designs)
SHAPED = ("zv_cl", "zvd_cl")


def load_rows(folder: Path) -> pd.DataFrame:
    """Strategy rows of every finished case (+ the fixed-duration rows when the run finished)."""
    res = folder / "trade_study_results.csv"
    if res.exists():
        return pd.read_csv(res)
    rows = []
    for f in sorted((folder / "cases").glob("*.json")):
        rows += json.loads(f.read_text())["rows"]
    return pd.DataFrame(rows)


def _best(g: pd.DataFrame, keys, col: str):
    sub = g[g.strategy.isin(keys) & g[col].notna() & (g[col] < math.inf)]
    return sub.loc[sub[col].idxmin()] if len(sub) else None


def _pct(new, ref):
    return 100.0 * (ref - new) / ref if ref and math.isfinite(ref) and math.isfinite(new) else math.nan


def choice_label(rec: dict) -> str:
    """The twin's choice for a headline row, or why there is none (thrust first: a NO-GO payload
    gets no Monte Carlo, so 'no admissible route' would be the wrong reason)."""
    if rec["noisy_twin_strategy"] is None:
        return "NO-GO on thrust" if rec["thrust_to_weight"] < N_MIN else "NO-GO: no admissible route"
    return f"{rec['noisy_twin_strategy']} {_f(rec['noisy_twin_T_s'])} s"


def headline(rows: pd.DataFrame, level: str) -> list[dict]:
    out = []
    for cid, g in rows.groupby("case", sort=False):
        r0 = g.iloc[0]
        rec = {"noise": level, "case": cid, "mass_g": r0.mass_g, "length_m": r0.length_m,
               "distance_m": r0.distance_m, "thrust_to_weight": r0.thrust_to_weight}
        for tag, col, dcol in (("noisy", "expected_delivery_s", "duration_s"),
                               ("nominal", "nominal_delivery_s", "nominal_duration_s")):
            mc = g[g.get("monte_carlo", True).astype(bool)] if tag == "noisy" else g
            twin = _best(mc, TWIN, col)
            unsh = _best(mc, ("unshaped",), col)
            shaped = _best(mc, SHAPED, col)
            ruler = _best(mc, ("zv_ruler",), col)
            zv = _best(mc, ("zv_cl",), col)
            fixed = _best(mc, ("fixed",), col)
            rec.update({
                f"{tag}_twin_strategy": None if twin is None else twin.strategy,
                f"{tag}_twin_T_s": None if twin is None else twin[dcol],
                f"{tag}_twin_delivery_s": math.nan if twin is None else twin[col],
                f"{tag}_unshaped_delivery_s": math.nan if unsh is None else unsh[col],
                f"{tag}_shaped_delivery_s": math.nan if shaped is None else shaped[col],
                f"{tag}_ruler_zv_delivery_s": math.nan if ruler is None else ruler[col],
                f"{tag}_twin_zv_delivery_s": math.nan if zv is None else zv[col],
                f"{tag}_fixed_T_s": math.nan if fixed is None else fixed[dcol],
                f"{tag}_fixed_delivery_s": math.nan if fixed is None else fixed[col],
            })
            t, f = rec[f"{tag}_twin_delivery_s"], rec[f"{tag}_fixed_delivery_s"]
            rec[f"{tag}_gain_vs_fixed_pct"] = _pct(t, f)
            rec[f"{tag}_gain_shaped_vs_unshaped_pct"] = _pct(rec[f"{tag}_shaped_delivery_s"],
                                                             rec[f"{tag}_unshaped_delivery_s"])
            rec[f"{tag}_gain_twin_zv_vs_ruler_zv_pct"] = _pct(rec[f"{tag}_twin_zv_delivery_s"],
                                                              rec[f"{tag}_ruler_zv_delivery_s"])
            if tag == "noisy":
                res_col = "residual_swing_deg"
            else:
                res_col = "nominal_residual_deg"
            rec[f"{tag}_twin_residual_deg"] = math.nan if twin is None else twin.get(res_col)
            rec[f"{tag}_fixed_residual_deg"] = math.nan if fixed is None else fixed.get(res_col)
            if twin is not None and twin.strategy in SHAPED:
                rec[f"{tag}_twin_p_exceed"] = twin.get("p_exceed")
        out.append(rec)
    return out


def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def main():
    recs = []
    for folder in sorted((ROOT / "data" / "sim").glob("decision_trade_study*")):
        if folder.name.endswith("_quick") or not (folder / "cases").exists():
            continue
        level = "assumed" if folder.name == "decision_trade_study" else \
            folder.name.split("_noise")[-1] + " x position noise"
        recs += headline(load_rows(folder), level)
    df = pd.DataFrame(recs)
    DOCS.mkdir(parents=True, exist_ok=True)
    df.to_csv(DOCS / "trade_study_headline.csv", index=False)
    lines = ["# Trade study headline (generated by experiments/decision_trade_report.py)", "",
             "Delivery times are expected values at P(peak swing <= 15 deg) >= 0.95 with the "
             "given sensor noise (Monte Carlo, confirmed), or noise-free at the belief mean. "
             "'twin' = fastest of the twin's own options (best unshaped duration, ZV and ZVD from "
             "its closed-loop mode); 'fixed' = the status quo duration for every payload.", "",
             "| Noise | Payload | Move | twin choice | twin (s) | fixed (s) | gain vs fixed | "
             "shaped vs unshaped | twin ZV vs ruler ZV | noise-free: twin (s) / fixed (s) / gain |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        choice = choice_label(r)
        lines.append(
            f"| {r['noise']} | {r['mass_g']:g} g, {r['length_m']:g} m | {r['distance_m']:g} m | "
            f"{choice} | {_f(r['noisy_twin_delivery_s'])} | {_f(r['noisy_fixed_delivery_s'])} | "
            f"{_f(r['noisy_gain_vs_fixed_pct'], 1)} % | "
            f"{_f(r['noisy_gain_shaped_vs_unshaped_pct'], 1)} % | "
            f"{_f(r['noisy_gain_twin_zv_vs_ruler_zv_pct'], 1)} % | "
            f"{_f(r['nominal_twin_delivery_s'])} / {_f(r['nominal_fixed_delivery_s'])} / "
            f"{_f(r['nominal_gain_vs_fixed_pct'], 1)} % |")
    (DOCS / "trade_study_headline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
