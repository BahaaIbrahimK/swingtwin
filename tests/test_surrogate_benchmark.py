"""The fair ML benchmark of the surrogate (twin_core/surrogate/benchmark.py, nn.py): splits,
leakage, metrics, selection, the ARD rational-quadratic kernel, the NumPy inference of the
networks and a tiny end-to-end run. Fast: synthetic data, real data only where present."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from twin_core.decision.routes import SHAPERS
from twin_core.surrogate import benchmark as bm
from twin_core.surrogate.domain import bounds, input_names

DESIGN = Path(__file__).resolve().parents[1] / "data" / "sim" / "surrogate" / "design.parquet"


def _response(X, shaper):
    """A smooth stand-in for the simulator (peak and delivery both positive)."""
    lo, hi = bounds(shaper)
    U = (X - lo) / (hi - lo)
    peak = 5 + 10 * U[:, 3] * (1.2 - U[:, 4]) + 2 * np.sin(3 * U[:, 1]) + U[:, 0]
    deliv = 2 + 2 * U[:, 4] + 0.5 * np.cos(2 * U[:, 2]) + 0.3 * U[:, 3]
    if shaper != "none":
        peak = peak * (0.6 + 0.4 * np.abs(U[:, 5] - 0.5))
    return peak, deliv


def synthetic_design(n=(50, 60, 60), test_frac=0.2, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for shaper, n_s in zip(SHAPERS, n):
        lo, hi = bounds(shaper)
        X = lo + rng.random((n_s, len(lo))) * (hi - lo)
        peak, deliv = _response(X, shaper)
        d = pd.DataFrame(X, columns=list(input_names(shaper)))
        d["case_id"] = [f"doe-{shaper}-{i:04d}" for i in range(n_s)]
        d["shaper"] = shaper
        d["split"] = np.where(np.arange(n_s) < round(test_frac * n_s), "test", "train")
        d["peak_swing_deg"], d["delivery_time_s"] = peak, deliv
        d["censored"], d["total_duration_s"], d["settle_s"] = False, 3.0, 8.0
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=1)


# ----------------------------------------------------------------------------- splits
@pytest.mark.parametrize("source", ["synthetic", "design"])
def test_splits_are_disjoint_reproducible_and_keep_the_design_test_set(source):
    if source == "design":
        if not DESIGN.exists():
            pytest.skip("design.parquet not generated")
        df = pd.read_parquet(DESIGN)
    else:
        df = synthetic_design()
    s = bm.make_splits(df)
    assert s.case_id.is_unique and set(s.case_id) == set(df.case_id)
    split = df.set_index("case_id").split
    for shaper in SHAPERS:
        g = s[s.shaper == shaper]
        n = int((df.shaper == shaper).sum())
        # test = exactly the design-time test rows; validation drawn from the design-time train rows
        assert set(g.case_id[g.role == "test"]) == set(df.case_id[(df.shaper == shaper) & (df.split == "test")])
        assert (split[g.case_id[g.role == "val"]] == "train").all()
        assert (g.role == "val").sum() == round(0.2 * n)
        assert set(g.role) == {"train", "val", "test"}
    # reproducible, independent of the row order, and seed-dependent
    pd.testing.assert_frame_equal(s, bm.make_splits(df.sample(frac=1.0, random_state=9)))
    other = bm.make_splits(df, seed=bm.SEED + 1)
    assert set(other.case_id[other.role == "val"]) != set(s.case_id[s.role == "val"])
    if source == "design":
        stored = Path(__file__).resolve().parents[1] / "docs" / "surrogate" / "benchmark" / "splits.csv"
        if stored.exists():  # the published split is the one the seed gives
            pd.testing.assert_frame_equal(pd.read_csv(stored), s)
        counts = s.groupby(["shaper", "role"]).size()
        assert counts["none"].to_dict() == {"test": 100, "train": 300, "val": 100}
        assert counts["zv"].to_dict() == {"test": 160, "train": 480, "val": 160}


def test_benchmark_data_refuses_a_split_that_moves_test_rows():
    df = synthetic_design()
    s = bm.make_splits(df)
    s.loc[s.index[s.role == "test"][0], "role"] = "train"
    with pytest.raises(ValueError, match="test rows"):
        bm.BenchmarkData(df, s)
    with pytest.raises(ValueError):
        bm.BenchmarkData(df, bm.make_splits(df)).arrays("zv", "peak", "everything")


class _Spy:
    """Wraps a model and records every array passed to fit and predict."""

    seen: list = []

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y):
        _Spy.seen.append(("fit", np.array(X, float)))
        self.inner.fit(X, y)
        return self

    def predict(self, X, return_std=False):
        _Spy.seen.append(("predict", np.array(X, float)))
        return self.inner.predict(X, return_std=return_std)

    def __getattr__(self, item):  # gp, n_params, ... of the wrapped model
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)


def test_test_rows_never_reach_the_search_or_the_selection(monkeypatch):
    """Every array a model sees during search and selection is free of test rows, and the
    validation rows are only predicted, never fitted (mutation-checked: a leak fails this)."""
    df = synthetic_design()
    data = bm.BenchmarkData(df, bm.make_splits(df))
    build = bm.build_model
    monkeypatch.setattr(bm, "build_model", lambda f, p, seed=0: _Spy(build(f, p, seed)))
    _Spy.seen = []
    for shaper, output in (("zv", "peak"), ("none", "delivery")):
        rows = []
        for i, params in enumerate([{"degree": 1, "alpha": 0.0}, {"degree": 2, "alpha": 1e-3}]):
            r = bm.evaluate_config("poly", params, data, shaper, output)
            r["config_id"] = f"poly-g{i:02d}"
            rows.append(r)
        r = bm.evaluate_config("gp", {"kernel": "matern52", "ard": True, "structure": "single",
                                      "target": "log"}, data, shaper, output)
        assert r["status"] == "ok"
        _, yva, _ = data.arrays(shaper, output, "val")
        bm.select_config(rows, yva, lambda r: bm.complexity("poly", r["params"], 7))
        Xte = data.arrays(shaper, output, "test")[0]
        Xva = data.arrays(shaper, output, "val")[0]
        for kind, X in _Spy.seen:
            hits_test = (np.abs(X[:, None, :X.shape[1]] - Xte[None, :, :X.shape[1]]).max(-1) == 0).any() \
                if X.shape[1] == Xte.shape[1] else False
            assert not hits_test, f"a test row reached {kind}"
            if kind == "fit" and X.shape[1] == Xva.shape[1]:
                assert not (np.abs(X[:, None] - Xva[None]).max(-1) == 0).any(), "validation row fitted"
        _Spy.seen = []


# ----------------------------------------------------------------------------- metrics
def test_point_metrics_on_hand_computed_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    mu = np.array([1.5, 2.0, 2.0, 5.0])  # e = mu - y = [0.5, 0, -1, 1]
    m = bm.point_metrics(y, mu)
    assert m["bias"] == pytest.approx(0.125)
    assert m["rmse"] == pytest.approx(0.75)  # sqrt(2.25 / 4)
    assert m["mae"] == pytest.approx(0.625)
    assert m["maxae"] == pytest.approx(1.0)
    assert m["r2"] == pytest.approx(1 - 2.25 / 5.0)
    assert m["nrmse"] == pytest.approx(0.75 / 3.0)


def test_probabilistic_metrics_on_hand_computed_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    mu = np.array([1.5, 2.0, 2.0, 5.0])
    sd = np.array([0.5, 1.0, 0.5, 2.0])  # |e| / sd = [1, 0, 2, 0.5]
    p = bm.prob_metrics(y, mu, sd)
    assert p["cov1"] == pytest.approx(0.75) and p["cov2"] == pytest.approx(1.0)
    assert p["sharpness"] == pytest.approx(1.0)
    # CRPS of N(0,1) at 0 is 2 phi(0) - 1/sqrt(pi); NLL is log(2 pi)/2
    assert bm.crps_gaussian(0.0, 0.0, 1.0) == pytest.approx(2 * norm.pdf(0) - 1 / math.sqrt(math.pi))
    assert bm.nll_gaussian(0.0, 0.0, 1.0) == pytest.approx(0.5 * math.log(2 * math.pi))
    # the closed form equals the definition, integral of (F(x) - 1{x >= y})^2
    for yy, m_, s_ in ((0.3, -0.2, 0.7), (2.0, 0.0, 0.5)):
        num = quad(lambda x: norm.cdf(x, m_, s_) ** 2, -np.inf, yy)[0] + \
            quad(lambda x: (1 - norm.cdf(x, m_, s_)) ** 2, yy, np.inf)[0]
        assert bm.crps_gaussian(yy, m_, s_) == pytest.approx(num, rel=1e-6)
    # calibration curve: at the 68.27 % level the interval is +-1 sd -> 3 of 4 inside
    assert bm.calibration_curve(y, mu, sd, [norm.cdf(1) - norm.cdf(-1)])[0] == pytest.approx(0.75)
    # Spearman rho(|e|, sd): |e| = [.5, 0, 1, 1], sd = [.5, 1, .5, 2]
    from scipy.stats import spearmanr

    assert p["spearman"] == pytest.approx(spearmanr([0.5, 0, 1, 1], sd).statistic)
    assert math.isnan(bm.prob_metrics(y, mu, np.full(4, 0.7))["spearman"])  # constant sd


# ----------------------------------------------------------------------------- selection
def _rows(preds, ids=None):
    y = np.zeros(len(preds[0]))
    return [{"config_id": ids[i] if ids else f"c{i}", "val_pred": list(p), "params": {"k": i},
             "val_rmse": float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))}
            for i, p in enumerate(preds)], y


def test_selection_picks_the_validation_best_configuration():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 200)
    preds = [base * 1.0, base * 0.4, base * 0.9, base * 2.0]  # config 1 is best by far
    rows, y = _rows(preds)
    simplest_first = lambda r: -r["params"]["k"]  # noqa: E731 - config 3 "simplest", 1 complex
    assert bm.select_config(rows, y, simplest_first, rule="min")["chosen"] == "c1"
    sel = bm.select_config(rows, y, simplest_first, rule="1se")
    assert sel["chosen"] == "c1" and sel["best"] == "c1" and sel["within_noise"] == ["c1"]
    # failed configurations never win
    rows.append({"config_id": "c9", "val_pred": None, "params": {"k": 99}, "val_rmse": math.inf})
    assert bm.select_config(rows, y, simplest_first)["chosen"] == "c1"


def test_one_standard_error_rule_prefers_the_simpler_configuration_within_noise():
    rng = np.random.default_rng(1)
    e0, e1 = rng.normal(0, 1, (2, 150))  # independent errors of (almost) the same size
    e1 *= 1.01 * np.sqrt(np.mean(e0**2) / np.mean(e1**2))
    far = 1.5 * e0  # clearly worse and the simplest of all
    rows, y = _rows([e0, e1, far])
    complexity = lambda r: ({0: 2, 1: 1, 2: 0}[r["params"]["k"]],)  # noqa: E731
    sel = bm.select_config(rows, y, complexity, rule="1se")
    assert sel["best"] == "c0"  # RMSE(c1) is 1 % higher
    assert set(sel["within_noise"]) == {"c0", "c1"}  # 1 % is well inside the bootstrap SE
    assert sel["chosen"] == "c1"  # simpler; the far simpler c2 is not within noise
    assert 0 < sel["diff_of_chosen"] <= sel["se_of_chosen"]


# ----------------------------------------------------------------------------- spaces
def test_search_spaces_have_the_equal_budget_and_reproducible_random_draws():
    for family in ("poly", "rbf", "gp"):
        g = bm.grid_configs(family)
        assert len(g) == bm.BUDGET
        assert len({json.dumps(c, sort_keys=True) for c in g}) == bm.BUDGET
    for family in ("nn", "hgb"):
        a, b = bm.random_configs(family), bm.random_configs(family)
        assert a == b and len(a) == bm.STAGE1
        assert len({json.dumps(c, sort_keys=True) for c in a}) == bm.STAGE1
        rows = [{"config_id": f"{family}-r{i:02d}", "params": c, "val_rmse": float(i)}
                for i, c in enumerate(a)]
        s2 = bm.stage2_configs(family, rows, task_index=2)
        assert s2 == bm.stage2_configs(family, rows, task_index=2)
        assert len(s2) == bm.BUDGET - bm.STAGE1
        keys = {json.dumps(c, sort_keys=True) for c in a}
        assert not keys & {json.dumps(c, sort_keys=True) for c in s2}
        for c in s2:
            parents = a[:bm.TOP_K]
            changed = min(sum(c[k] != p[k] for k in c) for p in parents)
            assert 1 <= changed <= 4  # 1-2 moves (+ settings an optimiser switch makes canonical)
    lb = [c for c in bm.random_configs("nn") if c["optimizer"] == "lbfgs"]
    assert lb and all(c["lr"] is None and c["batch_size"] is None for c in lb)


def test_rational_quadratic_ard_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(7, 3))
    k = bm.RationalQuadraticARD(np.array([0.7, 1.3, 2.0]), 0.8)
    K, G = k(X, eval_gradient=True)
    assert G.shape == (7, 7, 4)
    theta = k.theta.copy()
    for i in range(len(theta)):
        h = np.zeros_like(theta)
        h[i] = 1e-6
        num = (k.clone_with_theta(theta + h)(X) - k.clone_with_theta(theta - h)(X)) / 2e-6
        np.testing.assert_allclose(G[..., i], num, atol=1e-7)
    # isotropic limit equals scikit-learn's RationalQuadratic
    from sklearn.gaussian_process.kernels import RationalQuadratic

    iso = bm.RationalQuadraticARD(1.1, 0.6)
    np.testing.assert_allclose(iso(X), RationalQuadratic(1.1, 0.6)(X), rtol=1e-12)
    np.testing.assert_allclose(iso(X, X[:3]), RationalQuadratic(1.1, 0.6)(X, X[:3]), rtol=1e-12)


def test_gp_complexity_counts_the_fitted_hyperparameters():
    df = synthetic_design()
    data = bm.BenchmarkData(df, bm.make_splits(df))
    X, y, _ = data.arrays("zv", "peak", "train")
    for p in ({"kernel": "rq", "ard": True, "structure": "two_scale", "target": "identity"},
              {"kernel": "matern32", "ard": False, "structure": "linear", "target": "log"}):
        gp = bm.KernelGp(**p, restarts=0).fit(X, y)
        assert gp.n_hyper == bm.gp_n_hyper(p, X.shape[1])


# ----------------------------------------------------------------------------- networks
@pytest.mark.parametrize("cfg_kw", [
    dict(depth=3, width=16, activation="gelu", residual=True, layernorm=True, head="nll"),
    dict(depth=2, width=8, activation="silu", residual=False, layernorm=False, head="mse",
         init="xavier"),
    dict(depth=1, width=8, activation="tanh", head="beta_nll"),
    dict(depth=2, width=8, activation="relu", layernorm=True, head="mse"),
])
def test_numpy_inference_equals_the_torch_network(cfg_kw):
    torch = pytest.importorskip("torch")
    from twin_core.surrogate import nn

    cfg = nn.NNConfig(members=3, **cfg_kw)
    net = nn._build_torch(cfg, 5, torch.Generator().manual_seed(0), members=3)
    X = np.random.default_rng(0).normal(size=(11, 5)).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.as_tensor(X).expand(3, 11, 5)).numpy()
    np.testing.assert_allclose(nn.forward_numpy(nn._export(net, cfg), cfg, X), ref,
                               rtol=1e-5, atol=1e-5)
    assert sum(p.numel() for p in net.parameters()) == 3 * cfg.n_params(5)


def test_nn_ensemble_fits_a_smooth_function_and_reports_its_uncertainty():
    pytest.importorskip("torch")
    from twin_core.surrogate.nn import NNConfig, NnEnsembleSurrogate

    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (80, 2))
    y = 3 + np.sin(2 * X[:, 0]) + X[:, 1] ** 2
    Xq = rng.uniform(-1, 1, (50, 2))
    yq = 3 + np.sin(2 * Xq[:, 0]) + Xq[:, 1] ** 2
    fits = []
    for cfg in (NNConfig(depth=2, width=12, activation="tanh", optimizer="lbfgs", max_steps=120,
                         refit_full=True, log_target=True, weight_decay=1e-6, init="xavier"),
                NNConfig(depth=2, width=16, head="nll", optimizer="adamw", lr=2e-2,
                         batch_size=0, max_steps=400)):
        m = NnEnsembleSurrogate(cfg, seed=1).fit(X, y)
        mu, sd = m.predict(Xq, return_std=True)
        assert np.sqrt(np.mean((mu - yq) ** 2)) < 0.1 * np.std(yq)
        assert np.all(sd > 0) and np.all(np.isfinite(sd))
        assert np.allclose(m.predict(Xq), mu)
        assert set(np.bincount(m.folds)) == {16}  # 5 inner folds of the training rows
        fits.append(m)
    # refit_full: phase 2 trains every member on all rows for the median phase-1 length
    p1, p2 = fits[0].train_info["phase1"], fits[0].train_info["phase2"]
    assert p2["steps"] <= int(np.ceil(np.median(p1["best_step"])))
    assert "phase2" not in fits[1].train_info


# ----------------------------------------------------------------------------- comparison
def test_paired_bootstrap_of_the_rmse_difference():
    rng = np.random.default_rng(5)
    y = rng.normal(size=300)
    a = y + rng.normal(0, 0.1, 300)
    b = y + rng.normal(0, 0.3, 300)
    r = bm.paired_bootstrap_rmse_diff(y, a, b, n_boot=2000)
    assert r["ci_hi"] < 0 < r["ci_hi"] - r["ci_lo"] and r["p_a_better"] == 1.0
    assert r["diff"] == pytest.approx(r["rmse_a"] - r["rmse_b"])
    same = bm.paired_bootstrap_rmse_diff(y, a, a, n_boot=500)
    assert same["ci_lo"] == same["ci_hi"] == 0.0
    strata = np.repeat(["x", "y", "z"], 100)
    idx = bm.bootstrap_indices(300, 50, 0, strata)
    assert all(((idx >= 100 * k) & (idx < 100 * (k + 1))).sum(1).tolist() == [100] * 50
               for k in range(3))


def test_tiny_end_to_end_run_selects_refits_and_scores_once():
    df = synthetic_design()
    data = bm.BenchmarkData(df, bm.make_splits(df))
    shaper, output = "zv", "peak"
    d = len(input_names(shaper))
    configs = {"poly": bm.grid_configs("poly")[10:30:4],
               "rbf": [bm.grid_configs("rbf")[i] for i in (0, 15, 35)],
               "hgb": [c for c in bm.random_configs("hgb") if c["max_iter"] <= 200][:2]}
    _, yva, _ = data.arrays(shaper, output, "val")
    Xfit, yfit, _ = data.arrays(shaper, output, ("train", "val"))
    Xte, yte, _ = data.arrays(shaper, output, "test")
    base = bm.point_metrics(yte, np.full(len(yte), yfit.mean()))["rmse"]
    for family, cs in configs.items():
        rows = []
        for i, c in enumerate(cs):
            r = bm.evaluate_config(family, c, data, shaper, output)
            r["config_id"] = f"{family}-{i}"
            rows.append(r)
        sel = bm.select_config(rows, yva, lambda r: bm.complexity(family, r["params"], d))
        params = next(r["params"] for r in rows if r["config_id"] == sel["chosen"])
        model = bm.attach_cv_sigma(family, params, Xfit, yfit)
        mu, sd = model.predict(Xte, return_std=True)
        assert np.all(sd == model.sigma) and model.sigma > 0
        assert bm.point_metrics(yte, mu)["rmse"] < base
