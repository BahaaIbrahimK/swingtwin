"""Decide with the fast surrogate, re-checked by the exact simulator (Surrogate agent's rule).

The ``SurrogateForecaster`` (``data/sim/surrogate/forecaster.pkl``) forecasts every candidate
route; the exact ``SimulationForecaster`` (with the assumed sensor noise) then
  * re-checks the candidate about to be chosen with independent samples (``confirm_forecaster``):
    the surrogate under-predicts noisy shaped routes near 15 deg (0.10 vs 0.15), and this also
    removes the selection bias of choosing the fastest route that just passes;
  * forecasts every candidate whose samples fall outside the surrogate's training box
    (``fallback``), e.g. shapers designed from the twin's closed-loop mode (zeta ~ 0.1 > 0.06).

Reports the decision and its wall-clock time per stage. The payload belief is the one the twin
identified in ``decision_closed_loop.py`` (6.5 g on 0.30 m).

    .venv/Scripts/python experiments/decision_surrogate_decide.py [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from twin_core.decision.api import PayloadBelief
from twin_core.decision.decide import decide
from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.shaping import design_shaper
from twin_core.models.params import load_config
from twin_core.sensors.models import NOISE_PRESETS

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = tuple(np.round(np.arange(1.0, 3.51, 0.25), 2))  # the surrogate's move-time domain
START, GOAL = (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=200, help="surrogate samples per candidate")
    ap.add_argument("--confirm-samples", type=int, default=100)
    args = ap.parse_args()
    from twin_core.surrogate.forecaster import SurrogateForecaster

    config = load_config(ROOT / "configs" / "cf21bl_swingtwin.yaml")
    ident = json.loads((ROOT / "data" / "sim" / "decision_closed_loop" /
                        "closed_loop_validation.json").read_text())["identification"]
    belief = PayloadBelief.from_identification(ident)
    m_q = config.vehicle.mass
    surrogate = SurrogateForecaster.load(ROOT / "data" / "sim" / "surrogate" / "forecaster.pkl")
    out = {"belief": ident, "surrogate_noise": surrogate.noise is not None, "runs": {}}
    with SimulationForecaster(config, NOISE_PRESETS["assumed_inflight"], workers=args.workers,
                              delivery_samples=8, early_stop=(15.0, 0.05)) as exact:
        for name in ("free_support", "closed_loop"):
            design = design_shaper(name, belief, vehicle_mass=m_q, config=config)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                fast = decide(belief, START, GOAL, surrogate, vehicle_mass=m_q,
                              durations=DURATIONS, design=design, n_samples=args.n_samples)
                t_fast = time.perf_counter() - t0
            ood = [c for c in fast.candidates if c.evaluated and
                   np.any(getattr(c.forecast, "out_of_domain", False))]
            rec = {"design": design.as_dict(), "surrogate_only_s": t_fast,
                   "surrogate_only_choice": fast.summary()["best_admissible"],
                   "candidates_out_of_domain": len(ood),
                   "candidates_forecast": sum(c.evaluated for c in fast.candidates),
                   "ood_warnings": len(caught)}
            if name == "free_support" or not ood:
                runs0 = exact.runs
                t0 = time.perf_counter()
                dec = decide(belief, START, GOAL, surrogate, vehicle_mass=m_q, durations=DURATIONS,
                             design=design, n_samples=args.n_samples,
                             confirm_samples=args.confirm_samples, confirm_forecaster=exact,
                             fallback=exact)
                rec.update({"with_exact_checks_s": time.perf_counter() - t0,
                            "exact_runs": exact.runs - runs0, "decision": dec.summary(),
                            "fallback_candidates": sum(c.used_fallback for c in dec.candidates),
                            "failed_confirmations": sum(c.reason.startswith("failed confirmation")
                                                        for c in dec.candidates)})
            else:
                rec["note"] = ("the shapers designed from the closed-loop mode lie outside the "
                               "surrogate's training box (design zeta <= 0.06), so every shaped "
                               "candidate would fall back to exact simulation: not run here")
            out["runs"][name] = rec
            print(name, json.dumps({k: v for k, v in rec.items() if k != "decision"},
                                   default=float), flush=True)
            if "decision" in rec:
                print("   ", rec["decision"]["reasons"], flush=True)
    path = ROOT / "docs" / "decision" / "surrogate_decision.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"written {path}")


if __name__ == "__main__":
    main()
