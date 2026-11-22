"""Fair machine-learning benchmark of the swing-forecast surrogate (train / validation / test).

    .venv/Scripts/python experiments/surrogate_benchmark.py                 # every stage, resumable
    .venv/Scripts/python experiments/surrogate_benchmark.py --stage search --families nn gp
    .venv/Scripts/python experiments/surrogate_benchmark.py --stage select refit metrics

Protocol: ``twin_core/surrogate/benchmark.py`` (module docstring). Stages:

  splits     seeded train/validation split of the design-time train rows; test = design test rows
  search     60 configurations per family and (shaper, output) task, fitted on TRAIN, scored on
             VALIDATION (grid: poly, rbf, gp; 40 random + 20 local mutations: nn, hgb)
  select     validation RMSE with the one-standard-error parsimony rule
  refit      chosen configuration refitted on TRAIN+VALIDATION, TEST predicted once
  metrics    all test metrics per task and pooled per output, calibration curves
  seeds      the chosen NN configuration with 5 seeds (validation and test)
  bootstrap  paired bootstrap of test RMSE differences (NN vs GP, vs the deployed GP)
  timing     time of one full decision (27 routes x 200 samples), single-threaded
  decision   the 13 held-out (route, belief) scenarios of surrogate_validate.py, per forecaster
  summary    summary.json and generated markdown tables

Inputs: data/sim/surrogate/design.parquet, validation.parquet, forecaster.pkl (read only).
Outputs: docs/surrogate/benchmark/ (logs, choices, metrics), data/sim/surrogate/benchmark/
(raw search results with validation predictions, fitted models, the NN forecaster).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded fits and timings; the CPU is shared

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from twin_core.decision.routes import SHAPERS  # noqa: E402
from twin_core.models.params import load_config  # noqa: E402
from twin_core.surrogate import benchmark as bm  # noqa: E402
from twin_core.surrogate.forecaster import OutputModels, SurrogateForecaster  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
DATA = REPO / "data" / "sim" / "surrogate"
CACHE = Path(os.environ.get("SWINGTWIN_BENCH_CACHE", DATA / "benchmark"))  # overrides: smoke tests
OUT = Path(os.environ.get("SWINGTWIN_BENCH_OUT", REPO / "docs" / "surrogate" / "benchmark"))
WORKERS = 4
NN_SEEDS = (0, 1, 2, 3, 4)  # seed 0 = the reported model (fixed in advance)
N_BOOT = 10_000
DECISION_SEED = 7  # as experiments/surrogate_validate.py (common random numbers)
FAMILY_ORDER = ("poly", "rbf", "hgb", "gp", "nn")
NAMES = {"poly": "polynomial (ridge)", "rbf": "RBF interpolation", "gp": "Gaussian process",
         "nn": "neural network (deep ensemble)", "hgb": "gradient-boosted trees",
         "deployed_gp": "deployed GP (incumbent)", "mean": "mean baseline"}

_DATA: bm.BenchmarkData | None = None


# ============================================================================= helpers
def load_design() -> pd.DataFrame:
    return pd.read_parquet(DATA / "design.parquet")


def load_data() -> bm.BenchmarkData:
    return bm.BenchmarkData(load_design(), pd.read_csv(OUT / "splits.csv"))


def _init_worker():
    global _DATA
    _DATA = load_data()
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    warnings.simplefilter("ignore")


def _search_job(args):
    family, config_id, params, shaper, output = args
    row = bm.evaluate_config(family, params, _DATA, shaper, output, seed=0)
    row["config_id"] = config_id
    return row


def raw_path(family):
    return CACHE / "search_raw" / f"{family}.jsonl"


def read_raw(family) -> list[dict]:
    p = raw_path(family)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def _key(r):
    return (r["family"], r["shaper"], r["output"], r["config_id"])


def _expected_cost(job):
    family, _, params, shaper, _ = job
    n = 640 if shaper != "none" else 400
    if family == "nn":
        steps = bm.NN_STEPS[params["optimizer"]][params["budget"]]
        width_cost = params["width"] ** 2 * params["depth"] / 4096
        mult = 6.0 if params["optimizer"] == "lbfgs" else 1.0
        return steps * (1 + width_cost) * mult * (2 if params["refit_full"] else 1) * n / 640
    if family == "gp":
        return 3000 * (2 if params["structure"] != "single" else 1) * (n / 640) ** 3
    return 10.0


# ============================================================================= stages
def stage_splits():
    df = load_design()
    splits = bm.make_splits(df)
    path = OUT / "splits.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        if not old.equals(splits):
            raise RuntimeError(f"{path} differs from the split the seed gives: refusing to "
                               "overwrite it (delete it deliberately to re-split)")
        print("splits: unchanged")
    else:
        splits.to_csv(path, index=False)
        print("splits written")
    print(splits.groupby(["shaper", "role"]).size().unstack())


def search_jobs_stage1(families, max_configs=None):
    jobs = []
    for family in families:
        if family in bm.RANDOM_SPACES:
            configs = [(f"{family}-r{i:02d}", c) for i, c in enumerate(bm.random_configs(family))]
        else:
            configs = [(f"{family}-g{i:02d}", c) for i, c in enumerate(bm.grid_configs(family))]
        configs = configs[:max_configs] if max_configs else configs
        for shaper, output in bm.TASKS:
            jobs += [(family, cid, c, shaper, output) for cid, c in configs]
    return jobs


def stage_search(families, workers=WORKERS, max_configs=None):
    (CACHE / "search_raw").mkdir(parents=True, exist_ok=True)
    done = {_key(r): r for f in families for r in read_raw(f)}
    jobs = [j for j in search_jobs_stage1(families, max_configs)
            if (j[0], j[3], j[4], j[1]) not in done]
    n_stage1 = (max_configs or bm.STAGE1)
    t0 = time.perf_counter()

    def stage2_for(family, shaper, output):
        rows = [r for k, r in done.items() if k[:3] == (family, shaper, output)
                and r["config_id"].startswith(f"{family}-r")]
        if len(rows) < n_stage1:
            return []
        n2 = (max_configs // 2 if max_configs else bm.BUDGET - bm.STAGE1)
        ti = bm.TASKS.index((shaper, output))
        out = []
        for j, c in enumerate(bm.stage2_configs(family, rows, ti, n=n2)):
            cid = f"{family}-m{j:02d}"
            if (family, shaper, output, cid) not in done:
                out.append((family, cid, c, shaper, output))
        return out

    pending_stage2 = {(f, s, o) for f in families if f in bm.RANDOM_SPACES for s, o in bm.TASKS}
    for f, s, o in list(pending_stage2):  # stage 1 already complete from an earlier run?
        extra = stage2_for(f, s, o)
        if extra or sum(1 for k in done if k[:3] == (f, s, o)
                        and k[3].startswith(f"{f}-r")) >= n_stage1:
            jobs += extra
            pending_stage2.discard((f, s, o))
    jobs.sort(key=_expected_cost, reverse=True)
    print(f"search: {len(done)} cached, {len(jobs)} to run on {workers} workers")
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        futures = {pool.submit(_search_job, j): j for j in jobs}
        n_done = 0
        while futures:
            for fut in as_completed(list(futures)):
                futures.pop(fut)
                row = fut.result()
                with open(raw_path(row["family"]), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, default=float) + "\n")
                done[_key(row)] = row
                n_done += 1
                if n_done % 25 == 0 or row["status"] != "ok":
                    print(f"  {n_done:4d} done ({time.perf_counter() - t0:6.0f} s): "
                          f"{row['config_id']} {row['shaper']}/{row['output']} "
                          f"val RMSE {row['val_rmse']:.4g} {row['status'][:60]}", flush=True)
                task = (row["family"], row["shaper"], row["output"])
                if task in pending_stage2:
                    extra = stage2_for(*task)
                    if extra:
                        pending_stage2.discard(task)
                        for j in extra:
                            futures[pool.submit(_search_job, j)] = j
                break  # re-enter as_completed with the updated set of futures
    write_search_logs(families)
    print(f"search done in {time.perf_counter() - t0:.0f} s")


def write_search_logs(families):
    for family in families:
        rows = read_raw(family)
        if not rows:
            continue
        flat = []
        for r in rows:
            d = {k: v for k, v in r.items() if k not in ("val_pred", "val_sd", "params",
                                                         "train_info")}
            d.update({f"p_{k}": v for k, v in r["params"].items()})
            d["params_json"] = json.dumps(r["params"], sort_keys=True)
            d["stage"] = ("grid" if "-g" in r["config_id"] else
                          "random" if "-r" in r["config_id"] else "mutation")
            flat.append(d)
        t = pd.DataFrame(flat).sort_values(["output", "shaper", "config_id"])
        t.to_csv(OUT / f"search_log_{family}.csv", index=False)


def stage_select(families, rule="1se"):
    data = load_data()
    chosen = json.loads((OUT / "chosen_configs.json").read_text()) if (
        OUT / "chosen_configs.json").exists() else {}
    for family in families:
        rows = read_raw(family)
        for shaper, output in bm.TASKS:
            task_rows = [r for r in rows if r["shaper"] == shaper and r["output"] == output]
            if not task_rows:
                continue
            _, yva, _ = data.arrays(shaper, output, "val")
            d = len(bm.input_names(shaper))
            sel = bm.select_config(task_rows, yva, lambda r: bm.complexity(family, r["params"], d),
                                   rule=rule)
            by_id = {r["config_id"]: r for r in task_rows}
            c, b = by_id[sel["chosen"]], by_id[sel["best"]]
            keep = ("val_bias", "val_rmse", "val_mae", "val_maxae", "val_r2", "val_nrmse",
                    "val_cov1", "val_cov2", "val_sharpness", "val_crps", "val_nll", "val_cal_err",
                    "val_spearman", "fit_s")
            chosen[f"{family}/{shaper}/{output}"] = {
                "family": family, "shaper": shaper, "output": output,
                "n_configs": len(task_rows), "n_failed": sum(r["status"] != "ok" for r in task_rows),
                "chosen_id": sel["chosen"], "params": c["params"],
                "complexity": list(bm.complexity(family, c["params"], d)),
                **{k: c.get(k) for k in keep},
                "best_id": sel["best"], "best_params": b["params"], "best_val_rmse": b["val_rmse"],
                "n_within_noise": len(sel["within_noise"]),
                "se_of_chosen": sel.get("se_of_chosen"), "diff_of_chosen": sel.get("diff_of_chosen"),
                "search_fit_s_total": float(sum(r["fit_s"] for r in task_rows))}
    (OUT / "chosen_configs.json").write_text(json.dumps(chosen, indent=1, default=float))
    t = pd.DataFrame(chosen.values())
    t.drop(columns=["params", "best_params"]).to_csv(OUT / "validation_selected.csv", index=False)
    print(t[["family", "shaper", "output", "chosen_id", "best_id", "val_rmse", "best_val_rmse",
             "n_within_noise", "n_failed"]].to_string())


def _refit_job(args):
    family, params, shaper, output, seed, roles = args
    X, y, ids = _DATA.arrays(shaper, output, roles)
    Xt, yt, idt = _DATA.arrays(shaper, output, "test" if "val" in roles else "val")
    t0 = time.perf_counter()
    model = bm.build_model(family, params, seed).fit(X, y)
    fit_s = time.perf_counter() - t0
    if family not in bm.PROBABILISTIC:
        bm.attach_cv_sigma(family, params, X, y, model=model)
    mu, sd = model.predict(Xt, return_std=True)
    return {"family": family, "shaper": shaper, "output": output, "seed": seed,
            "roles": list(roles), "fit_s": fit_s, "n_fit": len(y), "model": model,
            "case_id": idt.tolist(), "y": yt.tolist(), "mu": np.asarray(mu).tolist(),
            "sd": np.asarray(sd).tolist()}


def model_path(family, shaper, output, seed=0):
    return CACHE / "models" / f"{family}_{shaper}_{output}_seed{seed}.pkl"


def stage_refit(families, workers=WORKERS):
    """Refit every chosen configuration on TRAIN+VALIDATION and predict TEST (the only place the
    test rows are read, once per chosen model)."""
    chosen = json.loads((OUT / "chosen_configs.json").read_text())
    (CACHE / "models").mkdir(parents=True, exist_ok=True)
    jobs = [(c["family"], c["params"], c["shaper"], c["output"], 0, ("train", "val"))
            for c in chosen.values() if c["family"] in families
            and not model_path(c["family"], c["shaper"], c["output"]).exists()]
    jobs.sort(key=lambda j: {"nn": 0, "gp": 1}.get(j[0], 2))
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for r in pool.map(_refit_job, jobs):
            with open(model_path(r["family"], r["shaper"], r["output"]), "wb") as fh:
                pickle.dump(r, fh)
            print(f"  refit {r['family']} {r['shaper']}/{r['output']}: {r['fit_s']:.1f} s")
    rows = []
    for c in chosen.values():
        p = model_path(c["family"], c["shaper"], c["output"])
        if not p.exists():
            continue
        r = pickle.loads(p.read_bytes())
        rows += [{"family": r["family"], "shaper": r["shaper"], "output": r["output"],
                  "case_id": i, "y": y, "mu": m, "sd": s}
                 for i, y, m, s in zip(r["case_id"], r["y"], r["mu"], r["sd"])]
    rows += deployed_gp_predictions()
    rows += mean_baseline_predictions()
    pd.DataFrame(rows).to_csv(OUT / "test_predictions.csv", index=False)


def deployed_gp_predictions() -> list[dict]:
    """The incumbent: the deployed forecaster's GPs (fitted on the same TRAIN+VALIDATION rows,
    i.e. the design-time train rows), read only."""
    data = load_data()
    fc = SurrogateForecaster.load(DATA / "forecaster.pkl", noise=None)
    rows = []
    for shaper in SHAPERS:
        X, _, ids = data.arrays(shaper, "peak", "test")
        pk, pk_sd, dl, dl_sd = fc.predict(shaper, X)
        if fc.models[shaper].delivery_after_route:
            raise RuntimeError("deployed model predicts delivery after the route")
        for output, mu, sd in (("peak", pk, pk_sd), ("delivery", dl, dl_sd)):
            _, y, ids2 = data.arrays(shaper, output, "test")
            assert (ids == ids2).all()
            rows += [{"family": "deployed_gp", "shaper": shaper, "output": output, "case_id": i,
                      "y": a, "mu": m, "sd": s} for i, a, m, s in zip(ids, y, mu, sd)]
    return rows


def mean_baseline_predictions() -> list[dict]:
    data = load_data()
    rows = []
    for shaper, output in bm.TASKS:
        _, y, _ = data.arrays(shaper, output, ("train", "val"))
        _, yt, ids = data.arrays(shaper, output, "test")
        rows += [{"family": "mean", "shaper": shaper, "output": output, "case_id": i, "y": a,
                  "mu": float(y.mean()), "sd": float(y.std())} for i, a in zip(ids, yt)]
    return rows


def stage_metrics():
    pred = pd.read_csv(OUT / "test_predictions.csv")
    fit_s = {}
    for p in (CACHE / "models").glob("*_seed0.pkl"):
        r = pickle.loads(p.read_bytes())
        fit_s[(r["family"], r["shaper"], r["output"])] = r["fit_s"]
    rows, curves = [], []
    for (family, output), g in pred.groupby(["family", "output"], sort=False):
        parts = [(s, g[g.shaper == s]) for s in SHAPERS] + [("pooled", g)]
        for shaper, h in parts:
            if h.empty:
                continue
            m = {"family": family, "output": output, "shaper": shaper,
                 **bm.point_metrics(h.y, h.mu)}
            if family != "mean":
                m.update(bm.prob_metrics(h.y, h.mu, h.sd))
                if family not in bm.PROBABILISTIC + ("deployed_gp",):
                    m["spearman"] = math.nan  # constant sigma per task: no ranking information
                curves += [{"family": family, "output": output, "shaper": shaper,
                            "nominal": lv, "observed": ob}
                           for lv, ob in zip(bm.CAL_LEVELS, bm.calibration_curve(h.y, h.mu, h.sd))]
            m["fit_s"] = (fit_s.get((family, shaper, output), math.nan) if shaper != "pooled"
                          else sum(fit_s.get((family, s, output), math.nan) for s in SHAPERS))
            rows.append(m)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "test_metrics.csv", index=False)
    (OUT / "test_metrics.json").write_text(t.to_json(orient="records", indent=1))
    pd.DataFrame(curves).to_csv(OUT / "calibration_curves.csv", index=False)
    show = t[t.shaper == "pooled"][["family", "output", "rmse", "mae", "maxae", "r2", "crps",
                                    "cov2"]]
    print(show.round(4).to_string())


def stage_seeds(workers=WORKERS):
    chosen = json.loads((OUT / "chosen_configs.json").read_text())
    jobs = []
    for c in chosen.values():
        if c["family"] != "nn":
            continue
        for seed in NN_SEEDS:
            for roles in (("train",), ("train", "val")):
                if seed == 0:
                    continue  # seed 0: the search fit (validation) and the main refit (test)
                jobs.append(("nn", c["params"], c["shaper"], c["output"], seed, roles))
    path = CACHE / "nn_seeds.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else []
    have = {(r["shaper"], r["output"], r["seed"], tuple(r["roles"])) for r in cached}
    jobs = [j for j in jobs if (j[2], j[3], j[4], j[5]) not in have]
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for r in pool.map(_refit_job, jobs):
            r.pop("model")
            cached.append(r)
            path.write_bytes(pickle.dumps(cached))
            print(f"  seed {r['seed']} {r['shaper']}/{r['output']} on {'+'.join(r['roles'])}")
    rows = []
    raw = {(r["shaper"], r["output"], r["config_id"]): r for r in read_raw("nn")}
    for c in chosen.values():
        if c["family"] != "nn":
            continue
        s, o = c["shaper"], c["output"]
        r0 = raw[(s, o, c["chosen_id"])]
        data = load_data()
        _, yva, _ = data.arrays(s, o, "val")
        rows.append({"shaper": s, "output": o, "seed": 0, "split": "val",
                     **bm.point_metrics(yva, r0["val_pred"])})
        m0 = pickle.loads(model_path("nn", s, o).read_bytes())
        rows.append({"shaper": s, "output": o, "seed": 0, "split": "test",
                     **bm.point_metrics(m0["y"], m0["mu"])})
        for r in cached:
            if r["shaper"] == s and r["output"] == o:
                rows.append({"shaper": s, "output": o, "seed": r["seed"],
                             "split": "test" if "val" in r["roles"] else "val",
                             **bm.point_metrics(r["y"], r["mu"])})
    t = pd.DataFrame(rows).sort_values(["output", "shaper", "split", "seed"])
    t.to_csv(OUT / "nn_seeds.csv", index=False)
    agg = t.groupby(["output", "shaper", "split"]).rmse.agg(["mean", "std", "min", "max", "count"])
    print(agg.round(4).to_string())


def stage_bootstrap():
    pred = pd.read_csv(OUT / "test_predictions.csv")
    seeds_path = CACHE / "nn_seeds.pkl"
    seed_preds = pickle.loads(seeds_path.read_bytes()) if seeds_path.exists() else []
    pairs = (("nn", "gp"), ("nn", "deployed_gp"), ("gp", "deployed_gp"))
    rows = []
    for output in bm.OUTPUTS:
        g = pred[pred.output == output]
        for shaper in SHAPERS + ("pooled",):
            h = g if shaper == "pooled" else g[g.shaper == shaper]
            wide = {f: h[h.family == f].sort_values(["shaper", "case_id"]) for f in h.family.unique()}
            for a, b in pairs:
                if a not in wide or b not in wide:
                    continue
                A, B = wide[a], wide[b]
                assert (A.case_id.to_numpy() == B.case_id.to_numpy()).all()
                strata = A.shaper.to_numpy() if shaper == "pooled" else None
                res = bm.paired_bootstrap_rmse_diff(A.y, A.mu, B.mu, N_BOOT, strata=strata)
                rows.append({"output": output, "shaper": shaper, "a": a, "b": b, "nn_seed": 0,
                             "n": len(A), **res})
            # every NN seed against the new GP and the deployed GP
            for seed in NN_SEEDS[1:]:
                sp = [r for r in seed_preds if r["output"] == output and r["seed"] == seed
                      and "val" in r["roles"] and (shaper == "pooled" or r["shaper"] == shaper)]
                if not sp:
                    continue
                S = pd.concat([pd.DataFrame({"shaper": r["shaper"], "case_id": r["case_id"],
                                             "y": r["y"], "mu": r["mu"]}) for r in sp])
                S = S.sort_values(["shaper", "case_id"])
                for b in ("gp", "deployed_gp"):
                    B = wide[b]
                    assert (S.case_id.to_numpy() == B.case_id.to_numpy()).all()
                    strata = S.shaper.to_numpy() if shaper == "pooled" else None
                    res = bm.paired_bootstrap_rmse_diff(S.y, S.mu, B.mu, N_BOOT, strata=strata)
                    rows.append({"output": output, "shaper": shaper, "a": "nn", "b": b,
                                 "nn_seed": seed, "n": len(S), **res})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "bootstrap.csv", index=False)
    print(t[t.nn_seed == 0].round(4).to_string())


def forecaster_for(family, noise, vehicle_mass) -> SurrogateForecaster:
    models = {}
    for s in SHAPERS:
        pk = pickle.loads(model_path(family, s, "peak").read_bytes())["model"]
        dl = pickle.loads(model_path(family, s, "delivery").read_bytes())["model"]
        models[s] = OutputModels(pk, dl)
    return SurrogateForecaster(models, vehicle_mass, noise=noise,
                               meta={"family": family, "source": "surrogate_benchmark"})


def stage_timing(families):
    deployed = SurrogateForecaster.load(DATA / "forecaster.pkl")
    vm = load_config(CONFIG).vehicle.mass
    rows = []
    for family in families + ["deployed_gp"]:
        fc = deployed if family == "deployed_gp" else forecaster_for(family, deployed.noise, vm)
        t = bm.decision_timing(fc)
        rows.append({"family": family, "decision_s": t.decision_s,
                     "per_prediction_us": t.per_prediction_us,
                     "single_call_ms": t.single_call_ms, "n_predictions": t.n_predictions})
        print(f"  {family:12s} decision {t.decision_s:.3f} s  single {t.single_call_ms:.2f} ms")
        if family == "nn":
            fc.save(CACHE / "forecaster_nn.pkl")
    pd.DataFrame(rows).to_csv(OUT / "timing.csv", index=False)


def stage_decision(families):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import surrogate_validate as sv  # the validation's own scenario code (same draws, same rules)

    val = pd.read_parquet(DATA / "validation.parquet")
    deployed = SurrogateForecaster.load(DATA / "forecaster.pkl", horizon_s=sv.HORIZON_S)
    vm = load_config(CONFIG).vehicle.mass
    ref = pd.read_csv(REPO / "docs" / "surrogate" / "results" / "validation.csv")
    out, summ = [], []
    for family in ["deployed_gp"] + families:
        if family == "deployed_gp":
            fc_noisy = deployed
        else:
            fc_noisy = forecaster_for(family, deployed.noise, vm)
            fc_noisy.horizon_s = sv.HORIZON_S
        fc_clean = SurrogateForecaster(fc_noisy.models, fc_noisy.vehicle_mass, noise=None,
                                       horizon_s=sv.HORIZON_S)
        with warnings.catch_warnings():  # out-of-domain samples are counted in ood_fraction
            warnings.simplefilter("ignore")
            rows, _ = sv.scenario_rows(fc_clean, fc_noisy, val,
                                       np.random.default_rng(DECISION_SEED))
        df = pd.DataFrame(rows)
        # the exact columns must equal the stored validation results
        for c in ("p_exceed_exact", "p95_exact", "p50_exact", "deliv_p90_exact"):
            a, b = df[c].to_numpy(float), ref[c].to_numpy(float)
            same = np.all((a == b) | (np.isinf(a) & np.isinf(b)) | np.isclose(a, b, atol=1e-9))
            if not same:
                raise RuntimeError(f"exact column {c} differs from validation.csv")
        df.insert(0, "family", family)
        out.append(df)
        clean = df[df.noise == "none"]
        dp90 = (clean.deliv_p90_exact - clean.deliv_p90_surrogate).replace([np.inf, -np.inf], np.nan)
        summ.append({
            "family": family, "scenarios": len(df),
            "go_agreement": int((df.go_exact == df.go_surrogate).sum()),
            "p_exceed_abs_error_mean": float(np.mean(np.abs(df.p_exceed_exact - df.p_exceed_surrogate))),
            "p_exceed_abs_error_max": float(np.max(np.abs(df.p_exceed_exact - df.p_exceed_surrogate))),
            "p95_abs_error_mean_deg": float(np.mean(np.abs(df.p95_exact - df.p95_surrogate))),
            "p95_abs_error_max_deg": float(np.max(np.abs(df.p95_exact - df.p95_surrogate))),
            "p95_error_mean_deg": float(np.mean(df.p95_surrogate - df.p95_exact)),
            "peak_rmse_per_sample_noise_free_deg": float(np.sqrt(np.mean(clean.peak_rmse_mean ** 2))),
            "deliv_p90_abs_error_mean_s": float(np.nanmean(np.abs(dp90))),
            "ood_samples": float(df.ood_fraction.mean())})
        if family == "deployed_gp":  # reproduces docs/surrogate/results/validation.csv?
            sur = [c for c in ref.columns if c.endswith("_surrogate")]
            diff = max(float(np.nanmax(np.abs(np.where(np.isinf(df[c]) & np.isinf(ref[c]), 0.0,
                                                        df[c].to_numpy(float) - ref[c].to_numpy(float)))))
                       for c in sur if df[c].dtype != bool)
            summ[-1]["max_abs_diff_vs_validation_csv"] = diff
    pd.concat(out).to_csv(OUT / "decision_check.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "decision_check_summary.csv", index=False)
    print(s.round(4).to_string())


# ----------------------------------------------------------------------------- summary tables
def _fmt(v, nd=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def stage_summary():
    t = pd.read_csv(OUT / "test_metrics.csv")
    lines = ["# Generated tables (experiments/surrogate_benchmark.py --stage summary)", ""]
    for output, unit in (("peak", "deg"), ("delivery", "s")):
        lines += [f"## Test metrics, {output} ({unit})", "",
                  "| Shaper | Model | Bias | RMSE | MAE | MaxAE | R² | NRMSE | cov ±1σ | cov ±2σ | "
                  "mean σ | CRPS | NLL | cal. err | Spearman ρ | fit (s) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for shaper in SHAPERS + ("pooled",):
            sub = t[(t.output == output) & (t.shaper == shaper)].set_index("family")
            for f in ("mean",) + FAMILY_ORDER + ("deployed_gp",):
                if f not in sub.index:
                    continue
                r = sub.loc[f]
                lines.append(
                    f"| {shaper} | {NAMES[f]} | {r.bias:+.3f} | {r.rmse:.3f} | {r.mae:.3f} | "
                    f"{r.maxae:.2f} | {r.r2:.4f} | {r.nrmse:.4f} | "
                    + " | ".join(_fmt(r.get(k)) for k in ("cov1", "cov2", "sharpness", "crps",
                                                         "nll", "cal_err"))
                    + f" | {_fmt(r.get('spearman'), 2)} | {_fmt(r.get('fit_s'), 1)} |")
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    chosen = json.loads((OUT / "chosen_configs.json").read_text())
    boot = pd.read_csv(OUT / "bootstrap.csv") if (OUT / "bootstrap.csv").exists() else None
    timing = pd.read_csv(OUT / "timing.csv") if (OUT / "timing.csv").exists() else None
    dec = (pd.read_csv(OUT / "decision_check_summary.csv")
           if (OUT / "decision_check_summary.csv").exists() else None)
    seeds = pd.read_csv(OUT / "nn_seeds.csv") if (OUT / "nn_seeds.csv").exists() else None
    summary = {
        "protocol": {"seed": bm.SEED, "budget_per_family_task": bm.BUDGET,
                     "random_stage1": bm.STAGE1, "selection": "validation RMSE, 1-SE rule",
                     "nn_members": bm.NN_MEMBERS, "nn_seeds": list(NN_SEEDS), "n_boot": N_BOOT},
        "chosen": chosen,
        "test_pooled": t[t.shaper == "pooled"].to_dict(orient="records"),
        "bootstrap": None if boot is None else boot.to_dict(orient="records"),
        "timing": None if timing is None else timing.to_dict(orient="records"),
        "decision": None if dec is None else dec.to_dict(orient="records"),
        "nn_seeds": None if seeds is None else seeds.groupby(["output", "shaper", "split"])
        .rmse.agg(["mean", "std", "min", "max"]).reset_index().to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("summary.json and tables.md written")


STAGES = ("splits", "search", "select", "refit", "metrics", "seeds", "bootstrap", "timing",
          "decision", "summary")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stage", nargs="*", choices=STAGES, default=list(STAGES))
    ap.add_argument("--families", nargs="*", choices=bm.FAMILIES, default=list(FAMILY_ORDER))
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--max-configs", type=int, default=None,
                    help="smoke test only: this many stage-1 configurations per family and task")
    args = ap.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (the CPU is shared with other simulations)")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for stage in STAGES:
        if stage not in args.stage:
            continue
        print(f"== {stage}", flush=True)
        if stage == "splits":
            stage_splits()
        elif stage == "search":
            stage_search(args.families, args.workers, args.max_configs)
        elif stage == "select":
            stage_select(args.families)
        elif stage == "refit":
            stage_refit(args.families, args.workers)
        elif stage == "metrics":
            stage_metrics()
        elif stage == "seeds":
            stage_seeds(args.workers)
        elif stage == "bootstrap":
            stage_bootstrap()
        elif stage == "timing":
            stage_timing(list(args.families))
        elif stage == "decision":
            stage_decision(list(args.families))
        elif stage == "summary":
            stage_summary()
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
