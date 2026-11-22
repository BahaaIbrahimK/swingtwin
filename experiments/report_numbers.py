"""Numbers the final report derives from stored results (no simulation).

* Criterion 3 of the proposal: the twin's 90 % prediction interval of the peak swing, from the
  forecast samples of the closed-loop validation, against the 120 flights flown with the true
  payload (``data/sim/decision_closed_loop/closed_loop_validation.json``). The proposal's test is
  ">= 17 of 20 held-out runs"; 120 runs give six such blocks and a tighter overall estimate.
* Criterion 4: residual swing at the drop point >= 50 % lower than the naive (best unshaped)
  route at equal or shorter delivery time, or delivery >= 15 % sooner, per trade-study case at
  the assumed noise and at half position noise (``trade_study_results.csv`` of each study).

Writes ``<Project>/report/notes/report_numbers.json``.

    .venv/Scripts/python experiments/report_numbers.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sim"
OUT = ROOT.parent / "report" / "notes" / "report_numbers.json"
SHAPED = ("zv_cl", "zvd_cl")


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def criterion3(path: Path = DATA / "decision_closed_loop" / "closed_loop_validation.json",
               level: float = 0.90, block: int = 20) -> dict:
    d = json.loads(path.read_text())
    forecast = np.asarray(d["forecast"]["peak_samples_deg"], dtype=float)
    realised = np.asarray(d["realised"]["peak_samples_deg"], dtype=float)
    lo, hi = np.quantile(forecast, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    inside = (realised >= lo) & (realised <= hi)
    k, n = int(inside.sum()), len(realised)
    blocks = [int(inside[i:i + block].sum()) for i in range(0, n - block + 1, block)]
    return {
        "forecast_samples": len(forecast), "interval_deg": [float(lo), float(hi)],
        "realised_runs": n, "inside": k, "coverage": k / n,
        "coverage_95ci": list(clopper_pearson(k, n)),
        "below": int((realised < lo).sum()), "above": int((realised > hi).sum()),
        "blocks_of_20_inside": blocks,
        "blocks_passing_17_of_20": sum(b >= 17 for b in blocks),
        "passes_85_percent": k / n >= 0.85,
    }


def criterion4(results_csv: Path) -> list[dict]:
    r = pd.read_csv(results_csv)
    rows = []
    for case, g in r.groupby("case", sort=False):
        g = g.set_index("strategy")
        u = g.loc["unshaped"]
        if not (bool(u.go) and math.isfinite(u.expected_delivery_s)):
            continue
        best = None
        for s in SHAPED:
            if s not in g.index:
                continue
            x = g.loc[s]
            if not (bool(x.go) and math.isfinite(x.expected_delivery_s)):
                continue
            sooner = (u.expected_delivery_s - x.expected_delivery_s) / u.expected_delivery_s
            lower = (u.residual_swing_deg - x.residual_swing_deg) / u.residual_swing_deg
            ok = sooner >= 0.15 or (lower >= 0.50 and x.expected_delivery_s <= u.expected_delivery_s)
            cand = {"shaper": s, "duration_s": float(x.duration_s),
                    "delivery_s": float(x.expected_delivery_s),
                    "residual_deg": float(x.residual_swing_deg),
                    "sooner": float(sooner), "residual_lower": float(lower), "met": bool(ok)}
            # the case's best shaped route: the one that meets the criterion, else the one
            # with the largest residual reduction
            if best is None or (cand["met"], cand["residual_lower"]) > (best["met"], best["residual_lower"]):
                best = cand
        rows.append({"case": case, "naive_duration_s": float(u.duration_s),
                     "naive_delivery_s": float(u.expected_delivery_s),
                     "naive_residual_deg": float(u.residual_swing_deg), "best_shaped": best,
                     "met": bool(best and best["met"])})
    return rows


def main() -> None:
    out = {
        "criterion3_closed_loop": criterion3(),
        "criterion4_assumed_noise": criterion4(DATA / "decision_trade_study" / "trade_study_results.csv"),
        "criterion4_half_noise": criterion4(DATA / "decision_trade_study_noise0.5"
                                            / "trade_study_results.csv"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    c3 = out["criterion3_closed_loop"]
    print(f"criterion 3: 90 % PI [{c3['interval_deg'][0]:.2f}, {c3['interval_deg'][1]:.2f}] deg "
          f"covers {c3['inside']}/{c3['realised_runs']} = {c3['coverage']:.3f} "
          f"(95 % CI {c3['coverage_95ci'][0]:.3f}-{c3['coverage_95ci'][1]:.3f}); "
          f"blocks of 20: {c3['blocks_of_20_inside']}")
    for key in ("criterion4_assumed_noise", "criterion4_half_noise"):
        rows = out[key]
        print(f"{key}: met in {sum(r['met'] for r in rows)} of {len(rows)} GO cases")
        for r in rows:
            b = r["best_shaped"]
            print(f"  {r['case']:20s} naive {r['naive_delivery_s']:.2f} s / {r['naive_residual_deg']:.2f} deg"
                  + (f" | {b['shaper']} {b['delivery_s']:.2f} s / {b['residual_deg']:.2f} deg, "
                     f"sooner {100 * b['sooner']:+.1f} %, residual -{100 * b['residual_lower']:.0f} %"
                     f" -> {'met' if b['met'] else 'not met'}" if b else " | no admissible shaped route"))
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
