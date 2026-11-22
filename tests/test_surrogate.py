"""The swing-forecast surrogate (M3 / Assignment 2): input space, design, models, noise term and
the ``SurrogateForecaster`` plumbing. Fast tests only; they need no generated data."""

import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, spearmanr

from twin_core.decision.api import Forecaster, PayloadBelief, SwingForecast
from twin_core.decision.routes import RouteSpec
from twin_core.models.params import GRAVITY, load_config
from twin_core.surrogate import domain, doe
from twin_core.surrogate.forecaster import (
    OutOfDomainError,
    OutOfDomainWarning,
    OutputModels,
    SurrogateForecaster,
    peak_reference_acceleration,
)
from twin_core.surrogate.models import (
    GpSurrogate,
    MlpSurrogate,
    PolynomialSurrogate,
    RbfSurrogate,
    cv_rmse,
    select_polynomial,
)
from twin_core.surrogate.noise import AdditiveNoise, NoiseTerm, crps_from_samples, noise_from_dict
from twin_core.surrogate.scores import baseline_scores, coverage, regression_scores
from twin_core.surrogate.train import delivery_target
from twin_core.surrogate.validation_cases import VEHICLE_MASS, validation_scenarios

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")
MQ = CONFIG.vehicle.mass


# ----------------------------------------------------------------------------- input space
def test_validation_vehicle_mass_matches_config():
    assert VEHICLE_MASS == MQ


def test_omega_true_is_the_free_support_frequency_with_the_mass_ratio():
    m, L = 0.012, 0.25
    assert domain.omega_true(m, L, MQ) == pytest.approx(math.sqrt(GRAVITY * (1 + m / MQ) / L))


@pytest.mark.parametrize("shaper", ["none", "zv", "zvd"])
def test_route_and_inputs_round_trip(shaper):
    lo, hi = domain.bounds(shaper)
    x = lo + np.array([0.3, 0.7, 0.2, 0.9, 0.4, 0.6, 0.5][: len(lo)]) * (hi - lo)
    route = domain.route_from_inputs(shaper, x, MQ)
    assert route.shaper == shaper
    X = domain.inputs_from_route(route, np.array([[x[0], x[1], x[2]]]), MQ)
    np.testing.assert_allclose(X[0], x, rtol=1e-12)


def test_frequency_ratio_is_design_over_true_frequency_per_sample():
    w_design = 6.5
    route = RouteSpec((0, 0, 1), (1, 0, 1), 2.0, shaper="zv", omega_n=w_design, zeta=0.02)
    samples = np.array([[0.010, 0.20, 0.1], [0.014, 0.35, 0.0]])
    X = domain.inputs_from_route(route, samples, MQ)
    for row, (m, L, _) in zip(X, samples):
        assert row[5] == pytest.approx(w_design / math.sqrt(GRAVITY * (1 + m / MQ) / L))
        assert row[6] == 0.02


def test_direction_is_not_an_input_but_vertical_moves_leave_the_domain():
    s = np.array([[0.012, 0.25, 0.1]])
    along_x = RouteSpec((0, 0, 1), (1, 0, 1), 2.0)
    along_diag = RouteSpec((0.5, 0.5, 1), (0.5 + math.sqrt(0.5), 0.5 + math.sqrt(0.5), 1), 2.0)
    np.testing.assert_allclose(domain.inputs_from_route(along_x, s, MQ),
                               domain.inputs_from_route(along_diag, s, MQ), rtol=1e-12)
    assert domain.route_geometry(RouteSpec((0, 0, 1), (1, 0, 1.2), 2.0)).vertical == pytest.approx(0.2)


def test_in_domain_and_outside_by():
    lo, hi = domain.bounds("none")
    X = np.vstack([lo, hi, (lo + hi) / 2, hi + 0.1 * (hi - lo)])
    np.testing.assert_array_equal(domain.in_domain(X, "none"), [True, True, True, False])
    np.testing.assert_allclose(domain.outside_by(X, "none"), [0, 0, 0, 0.1])


# ----------------------------------------------------------------------------- design
def test_maximin_lhs_is_latin_and_better_spread_than_random():
    rng = np.random.default_rng(1)
    U = doe.maximin_lhs(60, 5, rng, n_candidates=20)
    assert doe.is_latin(U)
    cmp = doe.compare_designs(60, 5, 60, rng)
    assert np.median(cmp["lhs"]) > np.median(cmp["random"])
    assert doe.min_pairwise_distance(U) >= np.max(cmp["lhs"][:20]) * 0.9


def test_random_design_is_usually_not_latin():
    assert not doe.is_latin(doe.random_design(50, 3, np.random.default_rng(0)))


# ----------------------------------------------------------------------------- models
def _quadratic(X):
    return 1.0 + 2 * X[:, 0] - X[:, 1] + 3 * X[:, 0] * X[:, 2] + X[:, 3] ** 2


def test_cv_selects_the_exact_polynomial_degree_from_training_data():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (80, 4))
    sel = select_polynomial(X, _quadratic(X), degrees=range(1, 5))
    assert sel.best.degree == 2
    Xt = rng.uniform(-1, 1, (30, 4))
    assert np.max(np.abs(sel.best.predict(Xt) - _quadratic(Xt))) < 1e-9


def test_cross_validation_never_fits_on_the_held_out_rows():
    """Leakage guard: every fold's model (and therefore its scaler) sees only training rows."""
    seen = []

    class Spy(PolynomialSurrogate):
        def fit(self, X, y):
            seen.append({tuple(r) for r in X})
            return super().fit(X, y)

    rng = np.random.default_rng(3)
    X = rng.uniform(size=(25, 2))
    cv_rmse(lambda: Spy(1), X, X.sum(1), folds=5)
    assert len(seen) == 5
    rows = [tuple(r) for r in X]
    for fit_rows in seen:
        held_out = [r for r in rows if r not in fit_rows]
        assert len(held_out) == 5  # exactly one fold kept out of each fit
    assert len(set().union(*[set(rows) - s for s in seen])) == 25  # every row held out once


def test_rbf_interpolates_and_mlp_beats_the_mean():
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(120, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 - X[:, 2]
    rbf = RbfSurrogate(0.0).fit(X, y)
    np.testing.assert_allclose(rbf.predict(X), y, atol=1e-8)
    Xt = rng.uniform(size=(60, 3))
    yt = np.sin(3 * Xt[:, 0]) + Xt[:, 1] ** 2 - Xt[:, 2]
    mlp = MlpSurrogate(hidden=(16,), seed=0).fit(X, y)
    assert regression_scores(yt, mlp.predict(Xt))["rmse"] < 0.2 * baseline_scores(y, yt)["rmse"]


def test_gp_fast_prediction_equals_scikit_learn_and_grows_away_from_data():
    rng = np.random.default_rng(5)
    X = rng.uniform(size=(80, 3))
    y = np.sin(4 * X[:, 0]) + X[:, 1]
    gp = GpSurrogate(n_restarts=0).fit(X, y)
    Xq = rng.uniform(size=(40, 3))
    mu, sd = gp.predict(Xq, return_std=True, include_noise=True)
    mu_ref, sd_ref = gp.gp.predict(gp.scaler.transform(Xq), return_std=True)
    np.testing.assert_allclose(mu, mu_ref, atol=1e-9)
    # the variance is a difference of O(amplitude) numbers: agreement to round-off, not 1e-12
    np.testing.assert_allclose(sd, sd_ref, rtol=1e-3, atol=1e-9)
    _, sd_in = gp.predict(X[:5], return_std=True)
    _, sd_far = gp.predict(X[:5] + 3.0, return_std=True)
    assert np.all(sd_far > 10 * sd_in)


# ----------------------------------------------------------------------------- scores
def test_regression_scores_on_known_values():
    s = regression_scores([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 5.0])
    assert s["rmse"] == pytest.approx(1.0)
    assert s["mae"] == pytest.approx(0.5)
    assert s["maxae"] == pytest.approx(2.0)
    assert s["nrmse"] == pytest.approx(1.0 / 3.0)
    assert s["r2"] == pytest.approx(1 - 4.0 / 5.0)
    assert baseline_scores([1.0, 3.0], [0.0, 4.0])["rmse"] == pytest.approx(2.0)
    assert coverage([0, 0, 0], [0.5, 1.5, 3.0], [1.0, 1.0, 1.0], k=2) == pytest.approx(2 / 3)


def test_censored_delivery_is_imputed_at_the_data_horizon():
    sub = pd.DataFrame({"censored": [False, True], "delivery_time_s": [3.0, math.inf],
                        "total_duration_s": [2.0, 2.5], "settle_s": [8.0, 8.0]})
    np.testing.assert_allclose(delivery_target(sub), [3.0, 10.5])
    np.testing.assert_allclose(delivery_target(sub, after_route=True), [1.0, 8.0])


# ----------------------------------------------------------------------------- noise term
def test_crps_matches_the_closed_form_for_a_normal_forecast():
    s = norm.ppf((np.arange(20000) + 0.5) / 20000)  # N(0,1) by quantiles
    expected = 2 * norm.pdf(0) - 1 / math.sqrt(math.pi)  # CRPS of N(0,1) at y = 0
    assert crps_from_samples(s, 0.0) == pytest.approx(expected, rel=1e-3)


def test_noise_term_recovers_its_parameters_and_limits():
    rng = np.random.default_rng(6)
    n = 4000
    w = rng.uniform(5, 12, n)
    delta = rng.normal(0.4, 1.5, n)
    M = np.exp(np.log(7.0) + 0.3 * np.log(w / 8.0) + rng.normal(0, 0.15, n))
    p0 = np.where(np.arange(n) % 2 == 0, rng.uniform(15, 30, n), rng.uniform(0, 5, n))
    df = pd.DataFrame({"noise_at_peak_deg": delta - 1.0, "window_s": w, "noise_max_deg": M,
                       "p0_deg": p0, "p_noisy_deg": np.maximum(np.abs(p0 + delta), M)})
    nt = NoiseTerm.fit(df)  # delta from the runs where the deterministic peak dominates
    assert (nt.mu_d, nt.sigma_d) == pytest.approx((0.4, 1.5), abs=0.08)
    assert (math.exp(nt.a), nt.c, nt.s_m) == pytest.approx((7.0, 0.3, 0.15), rel=0.1, abs=0.03)
    quiet = nt.sample(np.zeros(n), 8.0, rng)  # no deterministic swing: the noise maximum
    assert np.median(quiet) == pytest.approx(7.0, rel=0.05)
    loud = nt.sample(np.full(n, 30.0), 8.0, rng)  # a large swing: peak + noise at the peak
    assert np.mean(loud) == pytest.approx(30.4, abs=0.1)
    assert noise_from_dict(nt.to_dict()) == nt
    few = NoiseTerm.fit(df[df.p0_deg < 5])  # no dominated runs: falls back to the at-peak noise
    assert few.mu_d == pytest.approx(-0.6, abs=0.1)
    assert noise_from_dict(AdditiveNoise(1.0, 2.0).to_dict()) == AdditiveNoise(1.0, 2.0)


# ----------------------------------------------------------------------------- forecaster
class _Linear:
    """Stub surrogate y = c + w.x with a constant std: a known answer for the plumbing."""

    def __init__(self, w, c=0.0, sd=0.0):
        self.w, self.c, self.sd = np.asarray(w, float), c, sd

    def predict(self, X, return_std=False):
        mu = self.c + np.asarray(X) @ self.w[: np.asarray(X).shape[1]]
        return (mu, np.full(len(mu), self.sd)) if return_std else mu


def _stub_forecaster(**kw):
    # peak = 1000 * mass (deg); shaped peak also + 10 * r; delivery = move time + 1 s
    plain = OutputModels(_Linear([1000, 0, 0, 0, 0]), _Linear([0, 0, 0, 0, 1.0], c=1.0))
    shaped = OutputModels(_Linear([1000, 0, 0, 0, 0, 10.0, 0]), _Linear([0, 0, 0, 0, 1, 0, 0], c=1.0))
    return SurrogateForecaster({"none": plain, "zv": shaped, "zvd": shaped}, MQ, **kw)


BELIEF = PayloadBelief(mass=0.012, mass_std=0.0005, length=0.25, length_std=0.01,
                       damping=0.1, damping_std=0.02)


def test_forecaster_implements_the_protocol_and_maps_samples_correctly():
    f = _stub_forecaster(model_uncertainty=False)
    assert isinstance(f, Forecaster)
    w = 6.8
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0, shaper="zv", omega_n=w, zeta=0.01)
    fc = f.forecast(route, BELIEF, 50, np.random.default_rng(7))
    assert isinstance(fc, SwingForecast) and len(fc.peak_swing_deg) == 50
    samples = BELIEF.sample(50, np.random.default_rng(7))
    r = w / np.sqrt(GRAVITY * (1 + samples[:, 0] / MQ) / samples[:, 1])
    np.testing.assert_allclose(fc.peak_swing_deg, 1000 * samples[:, 0] + 10 * r, rtol=1e-12)
    np.testing.assert_allclose(fc.delivery_time_s, 3.0)
    assert fc.peak_accel_mps2 == pytest.approx(route.peak_acceleration(), rel=1e-12)
    assert not fc.out_of_domain.any()


@pytest.mark.parametrize("shaper", ["none", "zv", "zvd"])
def test_vectorised_peak_acceleration_equals_the_route_method(shaper):
    route = RouteSpec((0, 0, 1), (0.4, 0.9, 1), 1.7, shaper=shaper,
                      omega_n=None if shaper == "none" else 6.1, zeta=0.03)
    assert peak_reference_acceleration(route) == pytest.approx(route.peak_acceleration(), rel=1e-12)


def test_delivery_beyond_the_horizon_is_infinite():
    # delivery = move time + 1 s; the route lasts 2 s, so it must be inf once the horizon < 1 s
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0)
    rng = np.random.default_rng(8)
    finite = _stub_forecaster(model_uncertainty=False, horizon_s=1.5).forecast(route, BELIEF, 5, rng)
    late = _stub_forecaster(model_uncertainty=False, horizon_s=0.5).forecast(route, BELIEF, 5, rng)
    assert np.all(np.isfinite(finite.delivery_time_s)) and finite.delivery_quantile(0.9) == 3.0
    assert np.all(np.isinf(late.delivery_time_s)) and math.isinf(late.delivery_quantile(0.5))


def test_horizon_beyond_the_training_hold_is_refused():
    with pytest.raises(ValueError):
        _stub_forecaster(horizon_s=20.0)


def test_out_of_domain_samples_are_flagged_or_refused():
    edge = PayloadBelief(mass=0.0148, mass_std=0.001, length=0.25, length_std=0.01)
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0)
    with pytest.warns(OutOfDomainWarning):
        fc = _stub_forecaster().forecast(route, edge, 200, np.random.default_rng(9))
    samples = edge.sample(200, np.random.default_rng(9))
    np.testing.assert_array_equal(fc.out_of_domain, samples[:, 0] > 0.015)
    assert 0.2 < fc.fraction_out_of_domain < 0.8
    with pytest.raises(OutOfDomainError):
        _stub_forecaster(on_out_of_domain="raise").forecast(route, edge, 50, np.random.default_rng(9))
    climb = RouteSpec((0, 0, 1), (1.0, 0, 1.3), 2.0)  # level moves only
    with pytest.warns(OutOfDomainWarning):
        assert _stub_forecaster().forecast(climb, BELIEF, 10, np.random.default_rng(1)).out_of_domain.all()
    fast = RouteSpec((0, 0, 1), (1.0, 0, 1), 0.6)  # move time below the 1.0 s of the design
    with pytest.warns(OutOfDomainWarning):
        assert _stub_forecaster().forecast(fast, BELIEF, 10, np.random.default_rng(1)).out_of_domain.all()


def test_in_domain_forecast_issues_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutOfDomainWarning)
        _stub_forecaster().forecast(RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0), BELIEF, 100,
                                    np.random.default_rng(1))


def test_model_uncertainty_and_noise_term_widen_the_forecast():
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0)
    tight = BELIEF.__class__(0.012, 1e-9, 0.25, 1e-9)
    plain = OutputModels(_Linear([1000, 0, 0, 0, 0], sd=1.5), _Linear([0, 0, 0, 0, 1.0], c=1.0))
    f = SurrogateForecaster({"none": plain, "zv": plain, "zvd": plain}, MQ)
    fc = f.forecast(route, tight, 4000, np.random.default_rng(10))
    assert np.std(fc.peak_swing_deg) == pytest.approx(1.5, rel=0.05)
    assert np.mean(fc.peak_swing_deg) == pytest.approx(12.0, abs=0.1)
    noisy = SurrogateForecaster({"none": plain, "zv": plain, "zvd": plain}, MQ,
                                noise=NoiseTerm(0.0, 1.0, math.log(7.0), 0.0, 0.1))
    fn = noisy.forecast(route, tight, 4000, np.random.default_rng(10))
    assert np.std(fn.peak_swing_deg) > np.std(fc.peak_swing_deg)
    assert fn.p_exceed(15.0) > fc.p_exceed(15.0)


def test_forecast_many_equals_single_forecasts_with_common_samples():
    f = _stub_forecaster(model_uncertainty=False)
    routes = [RouteSpec((0, 0, 1), (1.0, 0, 1), T, shaper=s, omega_n=None if s == "none" else 6.6)
              for T in (1.5, 2.5) for s in ("none", "zv", "zvd")]
    many = f.forecast_many(routes, BELIEF, 30, np.random.default_rng(11))
    for route, fc in zip(routes, many):
        one = f.forecast(route, BELIEF, 30, np.random.default_rng(11))
        np.testing.assert_allclose(fc.peak_swing_deg, one.peak_swing_deg, rtol=1e-12)
        np.testing.assert_allclose(fc.delivery_time_s, one.delivery_time_s, rtol=1e-12)


def test_save_and_load_round_trip(tmp_path):
    f = _stub_forecaster(model_uncertainty=False, noise=AdditiveNoise(0.5, 0.0))
    path = f.save(tmp_path / "f.pkl")
    g = SurrogateForecaster.load(path)
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0)
    a = f.forecast(route, BELIEF, 20, np.random.default_rng(12))
    b = g.forecast(route, BELIEF, 20, np.random.default_rng(12))
    np.testing.assert_array_equal(a.peak_swing_deg, b.peak_swing_deg)
    assert SurrogateForecaster.load(path, noise=None).noise is None
    assert pickle.loads(pickle.dumps(f.models["none"])).delivery_after_route is False


def test_validation_scenarios_are_held_out_and_mostly_in_domain():
    for sc in validation_scenarios():
        belief = PayloadBelief(**sc["belief"])
        X, ok = _stub_forecaster().route_inputs(sc["route"], belief.sample(400, np.random.default_rng(0)))
        if sc["name"].startswith("edge"):
            assert 0.1 < np.mean(~ok) < 0.7
        else:
            assert np.mean(ok) > 0.97, sc["name"]


def test_end_to_end_gp_forecaster_recovers_quantiles_of_a_known_response():
    """A GP trained on a smooth stand-in response, served through the forecaster, reproduces the
    forecast quantiles that the response itself gives for the same belief samples."""
    def truth(X):  # deg: grows with distance/length and falls with move time
        return 30 * X[:, 3] / (X[:, 4] * (1 + 2 * X[:, 1])) + 200 * X[:, 0]

    rng = np.random.default_rng(13)
    lo, hi = domain.bounds("none")
    X = doe.scale(doe.maximin_lhs(150, 5, rng, 10), lo, hi)
    gp = GpSurrogate(n_restarts=0).fit(X, truth(X))
    const = _Linear([0, 0, 0, 0, 1.0], c=1.0)
    f = SurrogateForecaster({s: OutputModels(gp, const) for s in ("none", "zv", "zvd")}, MQ)
    route = RouteSpec((0, 0, 1), (1.1, 0, 1), 1.8)
    fc = f.forecast(route, BELIEF, 400, np.random.default_rng(14))
    samples = BELIEF.sample(400, np.random.default_rng(14))
    exact = truth(domain.inputs_from_route(route, samples, MQ))
    assert np.quantile(fc.peak_swing_deg, 0.95) == pytest.approx(np.quantile(exact, 0.95), abs=0.3)
    assert spearmanr(fc.peak_swing_deg, exact).statistic > 0.9


def test_log_target_back_transforms_and_scales_the_std():
    from twin_core.surrogate.models import LogTarget

    rng = np.random.default_rng(15)
    X = rng.uniform(size=(40, 2))
    y = np.exp(0.5 + X[:, 0] - 2 * X[:, 1])
    model = LogTarget(PolynomialSurrogate(1)).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, rtol=1e-10)
    model.inner.cv_rmse = 0.1  # a constant std in log units ...
    mu, sd = model.predict(X[:3], return_std=True)
    np.testing.assert_allclose(sd, 0.1 * mu)  # ... is a relative std after the transform
    assert model.degree == 1  # attributes of the inner model pass through
    with pytest.raises(ValueError):
        LogTarget(PolynomialSurrogate(1)).fit(X, y - 10)


def test_noise_worker_differences_paired_runs_exactly():
    """With noise switched off the 'noisy' run is the clean run: zero noise process."""
    from twin_core.surrogate.noise import run_noise_point

    case = {"case_id": "t", "shaper": "zv", "mass_kg": 0.012, "length_m": 0.25,
            "damping_per_s": 0.1, "distance_m": 0.5, "move_time_s": 1.5, "freq_ratio": 1.0,
            "design_zeta": 0.0, "settle_s": 1.0, "noise": "none", "seeds": [3]}
    (row,) = run_noise_point(case, CONFIG)
    assert row["p_noisy_deg"] == row["p0_deg"] > 1.0
    assert row["delta_deg"] == 0.0 and row["noise_max_deg"] == 0.0
    assert row["noise_at_peak_deg"] == 0.0 and row["window_s"] == pytest.approx(
        row["total_duration_s"] + 1.0, abs=0.011)


def test_out_of_domain_samples_can_be_answered_by_exact_simulation():
    from twin_core.decision.simulate import simulate_outcome

    route = RouteSpec((0, 0, 1), (0.2, 0, 1), 1.2)  # 0.2 m: below the 0.3 m of the design
    f = _stub_forecaster(on_out_of_domain="simulate", config=CONFIG, horizon_s=1.0,
                         model_uncertainty=False)
    samples = np.array([[0.012, 0.25, 0.1], [0.008, 0.30, 0.2]])
    fc = f.forecast_samples([route], samples, np.random.default_rng(16))[0]
    assert fc.n_simulated == 2 and fc.out_of_domain.all()
    for k, s in enumerate(samples):
        o = simulate_outcome(CONFIG, route, *s, settle_s=1.0)
        assert fc.peak_swing_deg[k] == o.peak_swing_deg
        assert fc.delivery_time_s[k] == o.delivery_time_s or (
            math.isinf(o.delivery_time_s) and math.isinf(fc.delivery_time_s[k]))
    with pytest.raises(ValueError):
        _stub_forecaster(on_out_of_domain="simulate")  # needs the model config


def test_noise_term_never_touches_the_delivery_time():
    """Coordination rule (decision.metrics): delivery time is noise-free, peak swing is not."""
    route = RouteSpec((0, 0, 1), (1.0, 0, 1), 2.0)
    clean = _stub_forecaster(model_uncertainty=False)
    noisy = _stub_forecaster(model_uncertainty=False,
                             noise=NoiseTerm(0.0, 2.0, math.log(7.0), 0.0, 0.3))
    a = clean.forecast(route, BELIEF, 300, np.random.default_rng(17))
    b = noisy.forecast(route, BELIEF, 300, np.random.default_rng(17))
    np.testing.assert_array_equal(a.delivery_time_s, b.delivery_time_s)
    assert not np.allclose(a.peak_swing_deg, b.peak_swing_deg)


def test_quantile_noise_recovers_known_conditional_quantiles():
    from twin_core.surrogate.noise import QuantileNoise

    rng = np.random.default_rng(18)
    p0 = rng.uniform(0, 25, 3000)
    df = pd.DataFrame({"p0_deg": p0, "p_noisy_deg": p0 + 1.0 + 2.0 * rng.standard_normal(3000)})
    qn = QuantileNoise.fit(df)
    Q = qn.quantiles([5.0, 20.0])
    assert Q[:, 9] == pytest.approx([6.0, 21.0], abs=0.25)  # median = p0 + 1
    assert Q[:, 17] - Q[:, 9] == pytest.approx([2.0 * 1.2816] * 2, abs=0.3)  # 90 % - 50 %
    s = qn.sample(np.full(20000, 12.0), 8.0, rng)
    assert np.median(s) == pytest.approx(13.0, abs=0.15)
    assert np.std(s) == pytest.approx(2.0, rel=0.08)
    assert noise_from_dict(qn.to_dict()) == qn


def test_shaper_aware_quantile_noise_shifts_only_its_shaper():
    from twin_core.surrogate.noise import QuantileNoise

    rng = np.random.default_rng(19)
    n = 3000
    p0 = rng.uniform(0, 25, n)
    shaper = rng.choice(["none", "zv", "zvd"], n)
    y = p0 + 1.0 + 2.0 * (shaper == "zvd") + rng.standard_normal(n)
    qn = QuantileNoise.fit(pd.DataFrame({"p0_deg": p0, "p_noisy_deg": y, "shaper": shaper}),
                           shapers=("zv", "zvd"))
    med = {s: np.median(qn.sample(np.full(8000, 10.0), 8.0, rng, shaper=s)) for s in ("none", "zv", "zvd")}
    assert med["none"] == pytest.approx(11.0, abs=0.15)
    assert med["zv"] == pytest.approx(11.0, abs=0.15)
    assert med["zvd"] == pytest.approx(13.0, abs=0.15)
    assert noise_from_dict(qn.to_dict()) == qn
