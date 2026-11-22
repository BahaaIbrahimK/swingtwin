"""The trained surrogate against the ground truth it replaces.

These tests load the forecaster produced by experiments/surrogate_study.py
(data/sim/surrogate/forecaster.pkl, git-ignored) and are skipped when it has not been built.
They fly fresh exact simulations that are in neither the training nor the test design.
"""

import time
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.api import Forecaster, PayloadBelief
from twin_core.decision.routes import RouteSpec
from twin_core.decision.simulate import simulate_outcome
from twin_core.models.params import load_config
from twin_core.surrogate.domain import omega_true
from twin_core.surrogate.forecaster import OutOfDomainWarning, SurrogateForecaster
from twin_core.surrogate.validation_cases import NOMINAL, designed_route

REPO = Path(__file__).resolve().parents[1]
FORECASTER = REPO / "data" / "sim" / "surrogate" / "forecaster.pkl"
CONFIG = load_config(REPO / "configs" / "cf21bl_swingtwin.yaml")

pytestmark = pytest.mark.skipif(not FORECASTER.exists(),
                                reason="run experiments/surrogate_study.py to build the forecaster")


@pytest.fixture(scope="module")
def forecaster():
    return SurrogateForecaster.load(FORECASTER)


# fresh points (not in the design): payload, route and the shaper's design error
CASES = [
    ("none", 0.012, 0.25, 0.13, 1.0, 1.5, 1.0),
    ("zv", 0.009, 0.31, 0.25, 0.7, 2.2, 0.93),
    ("zvd", 0.013, 0.20, 0.05, 1.3, 1.8, 1.07),
]


@pytest.mark.parametrize("shaper,m,L,b,D,T,r", CASES)
def test_surrogate_matches_a_fresh_exact_simulation(forecaster, shaper, m, L, b, D, T, r):
    w = float(omega_true(m, L, CONFIG.vehicle.mass))
    route = RouteSpec((0.3, -0.2, 1.0), (0.3 + D, -0.2, 1.0), T, shaper=shaper,
                      omega_n=None if shaper == "none" else r * w, zeta=0.0)
    exact = simulate_outcome(CONFIG, route, m, L, b, settle_s=6.0)
    X, ok = forecaster.route_inputs(route, np.array([[m, L, b]]))
    assert ok.all()
    pk, pk_sd, dl, dl_sd = forecaster.predict(shaper, X)
    # within 3 predictive std, and in any case within the accuracy the decision needs
    assert abs(pk[0] - exact.peak_swing_deg) <= max(3 * pk_sd[0], 1.5)
    assert abs(dl[0] - exact.delivery_time_s) <= max(3 * dl_sd[0], 0.6)


def test_deployed_forecaster_is_a_forecaster_and_fast_enough(forecaster):
    assert isinstance(forecaster, Forecaster)
    belief = PayloadBelief(**NOMINAL)
    routes = [designed_route(1.0, float(T), s, NOMINAL) for T in np.linspace(1.2, 3.4, 9)
              for s in ("none", "zv", "zvd")]
    rng = np.random.default_rng(0)
    forecaster.forecast_many(routes, belief, 200, rng)
    t = time.perf_counter()
    out = forecaster.forecast_many(routes, belief, 200, rng)
    elapsed = time.perf_counter() - t
    assert len(out) == 27 and all(len(f.peak_swing_deg) == 200 for f in out)
    assert elapsed < 2.0, f"a full decision took {elapsed:.2f} s (budget 1-2 s)"


def test_shaping_lowers_the_forecast_swing_like_the_simulator(forecaster):
    """The contract example (1 m in 1.5 s, 12 g on 0.25 m): plain > ZV > ZVD."""
    belief = PayloadBelief(0.012, 1e-6, 0.25, 1e-6, 0.13, 1e-6)
    routes = [designed_route(1.0, 1.5, s, NOMINAL) for s in ("none", "zv", "zvd")]
    fc = SurrogateForecaster.load(FORECASTER, noise=None, model_uncertainty=False)
    p = [np.median(f.peak_swing_deg) for f in fc.forecast_many(routes, belief, 20,
                                                                np.random.default_rng(1))]
    assert p[0] > p[1] > p[2]


def test_trained_forecaster_flags_routes_outside_its_box(forecaster):
    belief = PayloadBelief(**NOMINAL)
    with pytest.warns(OutOfDomainWarning):
        fc = forecaster.forecast(RouteSpec((0, 0, 1), (2.0, 0, 1), 2.0), belief, 20,
                                 np.random.default_rng(2))
    assert fc.out_of_domain.all()  # 2 m is beyond the 1.5 m of the design
