"""Generate the surrogate's data with the shared ground truth ``simulate_outcome``.

    .venv/Scripts/python experiments/surrogate_generate_data.py design      # main noise-free LHS
    .venv/Scripts/python experiments/surrogate_generate_data.py noise       # noise calibration
    .venv/Scripts/python experiments/surrogate_generate_data.py noise_targeted  # needs the study
    .venv/Scripts/python experiments/surrogate_generate_data.py validation  # exact forecasts

Everything is resumable: re-running a stage only simulates the cases that are missing.
Outputs (git-ignored): data/sim/surrogate/{design,noise,validation}.parquet.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker: the CPU is shared
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from twin_core.decision.api import PayloadBelief  # noqa: E402
from twin_core.models.params import load_config  # noqa: E402
from twin_core.surrogate.dataset import DATA_SETTLE_S, design_cases, generate  # noqa: E402
from twin_core.surrogate.doe import lhs_design, maximin_lhs, scale  # noqa: E402
from twin_core.surrogate.forecaster import SurrogateForecaster  # noqa: E402
from twin_core.surrogate.domain import bounds, omega_true  # noqa: E402
from twin_core.surrogate.noise import run_noise_point  # noqa: E402
from twin_core.surrogate.validation_cases import validation_scenarios  # noqa: E402

# ----------------------------------------------------------------------------- configuration
REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
OUT = REPO / "data" / "sim" / "surrogate"
SEED = 7
WORKERS = 4  # the CPU is shared with other agents: never more than 4
DESIGN_N = {"none": 500, "zv": 800, "zvd": 800}  # 5-D plain, 7-D shaped
TEST_FRACTION = 0.2  # held out at design time, never used for fitting or selection
MAXIMIN_CANDIDATES = 50
NOISE_N_POINTS = {"none": 24, "zv": 24, "zvd": 24}  # LHS points re-flown with sensor noise
NOISE_SEEDS = 4  # noise realisations per point
NOISE_SETTLE_S = 6.0  # the decision layer's forecast horizon (decision.simulate.SETTLE_S)
VALIDATION_SAMPLES = 40  # belief samples per held-out (route, belief) scenario
NOISE_TARGET_BAND_DEG = (8.0, 15.0)  # decision-relevant band of the noise-free peak (limit 15)
NOISE_TARGET_N = 16  # targeted points per shaper (adaptive extension of the noise calibration)
NOISE_TARGET_CANDIDATES = 4000  # LHS candidates screened with the trained surrogate (free)
# ---------------------------------------------------------------------------------------------


def design_stage(rng: np.random.Generator) -> list[dict]:
    cases = []
    for shaper, n in DESIGN_N.items():
        lo, hi = bounds(shaper)
        X = scale(maximin_lhs(n, len(lo), rng, MAXIMIN_CANDIDATES), lo, hi)
        split = np.where(rng.permutation(n) < round(TEST_FRACTION * n), "test", "train")
        for case, s in zip(design_cases(shaper, X, "doe", settle_s=DATA_SETTLE_S), split):
            case["split"] = str(s)
            cases.append(case)
    order = rng.permutation(len(cases))  # interleave shapers so checkpoints are balanced
    return [cases[i] for i in order]


def noise_stage(rng: np.random.Generator) -> list[dict]:
    """One job per LHS point: flown noise-free once and with NOISE_SEEDS noise seeds."""
    cases = []
    for shaper, n in NOISE_N_POINTS.items():
        lo, hi = bounds(shaper)
        X = scale(maximin_lhs(n, len(lo), rng, MAXIMIN_CANDIDATES), lo, hi)
        for case in design_cases(shaper, X, "noise", settle_s=NOISE_SETTLE_S,
                                 noise="assumed_inflight"):
            i = int(case["case_id"].rsplit("-", 1)[1])
            case["seeds"] = [int(s) for s in 1000 * (1 + "none zv zvd".split().index(shaper))
                             + 10 * i + np.arange(1, NOISE_SEEDS + 1)]
            case["role"] = "calibration" if i % 3 else "validation"  # every third point held out
            cases.append(case)
    return cases


def noise_targeted_stage(rng: np.random.Generator) -> list[dict]:
    """Adaptive extension of the noise calibration: the LHS calibration put few runs where the
    decision is made (noise-free peak just below the 15 deg limit). Screen LHS candidates with
    the trained surrogate (no simulation) and fly the ones whose predicted peak lies in the band,
    spread evenly over it. Every third point is held out, as in the first noise stage."""
    fc = SurrogateForecaster.load(OUT / "forecaster.pkl")
    cases = []
    for shaper in ("none", "zv", "zvd"):
        lo, hi = bounds(shaper)
        X = scale(lhs_design(NOISE_TARGET_CANDIDATES, len(lo), rng), lo, hi)
        p0 = fc.predict(shaper, X)[0]
        band = np.where((p0 >= NOISE_TARGET_BAND_DEG[0]) & (p0 <= NOISE_TARGET_BAND_DEG[1]))[0]
        ranked = band[np.argsort(p0[band])]
        pick = ranked[np.linspace(0, len(ranked) - 1, NOISE_TARGET_N).astype(int)]
        for case, p in zip(design_cases(shaper, X[pick], "noisetgt", settle_s=NOISE_SETTLE_S,
                                        noise="assumed_inflight"), p0[pick]):
            i = int(case["case_id"].rsplit("-", 1)[1])
            case["seeds"] = [int(s) for s in 5000 * (1 + "none zv zvd".split().index(shaper))
                             + 10 * i + np.arange(1, NOISE_SEEDS + 1)]
            case["role"] = "calibration" if i % 3 else "validation"
            case["p0_predicted"] = float(p)
            cases.append(case)
    return cases


def validation_stage(rng: np.random.Generator, vehicle_mass: float) -> list[dict]:
    cases = []
    for sc in validation_scenarios():
        belief = PayloadBelief(**sc["belief"])
        samples = belief.sample(VALIDATION_SAMPLES, np.random.default_rng(sc["seed"]))
        for k, (m, L, b) in enumerate(samples):
            route = sc["route"]
            base = {"case_id": f"val-{sc['name']}-{k:03d}", "scenario": sc["name"],
                    "shaper": route.shaper, "mass_kg": float(m), "length_m": float(L), "damping_per_s": float(b),
                    "distance_m": route.distance, "move_time_s": route.duration,
                    "direction_rad": sc.get("direction_rad", 0.0), "settle_s": DATA_SETTLE_S}
            if route.shaper != "none":
                w = float(omega_true(m, L, vehicle_mass))
                base.update(freq_ratio=route.omega_n / w, design_zeta=route.zeta)
            if sc.get("noise", "none") != "none":
                base.update(noise=sc["noise"], seed=sc["seed"] + k, settle_s=NOISE_SETTLE_S)
            cases.append(base)
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["design", "noise", "noise_targeted", "validation"])
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()
    workers = min(args.workers, 4)
    config = load_config(CONFIG)
    stage_seed = {"design": 0, "noise": 1, "validation": 2, "noise_targeted": 3}[args.stage]
    rng = np.random.default_rng([SEED, stage_seed])
    if args.stage == "design":
        cases = design_stage(rng)
    elif args.stage == "noise":
        cases = noise_stage(rng)
    elif args.stage == "noise_targeted":
        cases = noise_targeted_stage(rng)
    else:
        cases = validation_stage(rng, config.vehicle.mass)
    OUT.mkdir(parents=True, exist_ok=True)
    worker = run_noise_point if args.stage.startswith("noise") else None
    df = generate(cases, CONFIG, OUT / f"{args.stage}.parquet", workers=workers, worker=worker,
                  checkpoint_every=25 if worker is None else 6)
    summary = {"stage": args.stage, "cases": len(df), "workers": workers,
               "wall_s_per_case_mean": float(df["wall_s"].mean()),
               "sim_seconds_mean": float(df["sim_seconds"].mean()),
               "wall_s_per_sim_second": float((df["wall_s"] / df["sim_seconds"]).mean()),
               "censored": int(df["censored"].sum()) if "censored" in df else None}
    (OUT / f"{args.stage}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
