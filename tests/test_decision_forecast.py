"""The exact forecaster (closed-loop simulation per belief sample) and the shaper designs."""

import math
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.api import Forecaster, PayloadBelief
from twin_core.decision.decide import mean_belief
from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.metrics import peak_swing_deg
from twin_core.decision.routes import RouteSpec
from twin_core.decision.shaping import (
    closed_loop_design,
    design_shaper,
    fit_damped_mode,
    free_support_design,
    ruler_design,
)
from twin_core.decision.simulate import LEAD_S, simulate_outcome
from twin_core.models.params import GRAVITY, load_config
from twin_core.sensors.models import NOISE_PRESETS

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")
BEAD = PayloadBelief(0.012, 0.0003, 0.25, 0.0025, 0.13, 0.03)


# ---------------------------------------------------------------- kinematics
@pytest.mark.parametrize("kind,T,zeta", [("none", 1.5, 0.0), ("zv", 1.0, 0.1), ("zvd", 2.2, 0.03)])
def test_vectorised_peak_acceleration_equals_the_contract(kind, T, zeta):
    r = RouteSpec((0.1, 0.2, 1.0), (1.3, -0.4, 1.2), T, kind, 6.5, zeta)
    assert peak_acceleration(r) == pytest.approx(r.peak_acceleration(), rel=1e-12)


# ---------------------------------------------------------------- shaper designs
def test_free_support_and_ruler_designs_are_the_formulas():
    d = free_support_design(BEAD, 0.047)
    w = math.sqrt(GRAVITY * (1 + 0.012 / 0.047) / 0.25)  # 7.018 rad/s
    assert d.omega_n == pytest.approx(w, rel=1e-12) and d.omega_n == pytest.approx(7.018, abs=1e-3)
    assert d.zeta == pytest.approx(0.13 / (2 * w), rel=1e-12)
    r = ruler_design(0.25)
    assert r.omega_n == pytest.approx(math.sqrt(GRAVITY / 0.25)) and r.zeta == 0.0
    # proposal Sec. 2.3: the ruler frequency is sqrt(1 + mu) = 1.12 x too low for the bead
    assert d.omega_n / r.omega_n == pytest.approx(math.sqrt(1 + 0.012 / 0.047))
    assert design_shaper("ruler", ruler_length=0.25) == r
    with pytest.raises(ValueError):
        design_shaper("guess")


def test_damped_mode_fit_recovers_a_known_mode(rng):
    t = np.arange(0.0, 6.0, 0.01)
    wn, zeta = 6.3, 0.12
    wd = wn * math.sqrt(1 - zeta**2)
    theta = 0.05 * np.exp(-zeta * wn * t) * np.cos(wd * t + 0.4) + 0.002
    w_fit, z_fit, rms = fit_damped_mode(t + 3.0, theta + rng.normal(0, 1e-4, t.size), 5.5)
    assert w_fit == pytest.approx(wn, rel=2e-3) and z_fit == pytest.approx(zeta, rel=2e-2)
    assert rms < 2e-4


def test_closed_loop_mode_of_the_twin():
    """The controller damps the swing (zeta ~ 0.1, not b / 2w ~ 0.01); for the 0.25 m bead the
    frequency is the free-support one, for a 0.4 m string it is several percent off it."""
    d = closed_loop_design(CONFIG, BEAD)
    free = free_support_design(BEAD, CONFIG.vehicle.mass)
    assert d.omega_n == pytest.approx(free.omega_n, rel=0.02)
    assert 0.07 < d.zeta < 0.15 and d.zeta > 5 * free.zeta
    long = PayloadBelief(0.012, 0.0003, 0.40, 0.004, 0.13, 0.03)
    d_long = closed_loop_design(CONFIG, long)
    assert d_long.omega_n < 0.97 * free_support_design(long, CONFIG.vehicle.mass).omega_n


# ---------------------------------------------------------------- the forecaster
def test_noise_free_forecast_is_simulate_outcome():
    route = RouteSpec((0, 0, 1), (0.6, 0, 1), 1.2, "zv", 7.0, 0.1)
    f = SimulationForecaster(CONFIG, noise=None, workers=0, settle_s=3.0)
    assert isinstance(f, Forecaster)
    fc = f.forecast(route, mean_belief(BEAD), 1, np.random.default_rng(0))
    out, res = simulate_outcome(CONFIG, route, 0.012, 0.25, 0.13, settle_s=3.0,
                                return_result=True)
    t_stop = LEAD_S + route.total_duration
    assert fc.peak_swing_deg[0] == peak_swing_deg(res.truth, LEAD_S, t_stop + 2.0)
    assert fc.peak_swing_deg[0] == pytest.approx(out.peak_swing_deg, abs=1e-9)  # decays after
    assert fc.delivery_time_s[0] == out.delivery_time_s
    assert fc.residual_swing_deg[0] == peak_swing_deg(res.truth, t_stop + 0.5, t_stop + 2.0)
    assert fc.peak_accel_mps2 == pytest.approx(route.peak_acceleration(), rel=1e-12)
    assert fc.saturated_fraction == 0.0 and fc.min_tension_n > 0 and f.runs == 1


def test_noisy_forecast_common_random_numbers_in_a_process_pool():
    """Same generator seed -> same payload samples and noise seeds -> identical forecasts (also
    across worker processes); another seed -> other noise. Noise adds swing to the route's."""
    route = RouteSpec((0, 0, 1), (0.5, 0, 1), 1.5)
    with SimulationForecaster(CONFIG, NOISE_PRESETS["assumed_inflight"], workers=2,
                              delivery_samples=1, swing_window_s=1.0, settle_s=3.0) as f:
        a = f.forecast(route, BEAD, 3, np.random.default_rng(7))
        b = f.forecast(route, BEAD, 3, np.random.default_rng(7))
        c = f.forecast(route, BEAD, 3, np.random.default_rng(8))
    np.testing.assert_array_equal(a.peak_swing_deg, b.peak_swing_deg)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert not np.array_equal(a.peak_swing_deg, c.peak_swing_deg)
    assert len(a.peak_swing_deg) == 3 and len(a.delivery_time_s) == 1  # delivery: noise-free
    assert np.isfinite(a.delivery_time_s[0])
    assert np.mean(a.peak_swing_deg) > a.nominal_peak_swing_deg[0]


def test_batched_forecasts_equal_single_forecasts():
    routes = [RouteSpec((0, 0, 1), (0.4, 0, 1), 1.0), RouteSpec((0, 0, 1), (0.4, 0, 1), 1.0, "zvd",
                                                                   7.0, 0.1)]
    belief = PayloadBelief(0.012, 0.0003, 0.25, 0.0025, 0.13, 0.03)
    f = SimulationForecaster(CONFIG, noise=None, workers=0, settle_s=2.0)
    many = f.forecast_many(routes, belief, 2, seed=5)
    for r, m in zip(routes, many):
        one = f.forecast(r, belief, 2, np.random.default_rng(5))
        np.testing.assert_array_equal(m.peak_swing_deg, one.peak_swing_deg)
        np.testing.assert_array_equal(m.delivery_time_s, one.delivery_time_s)
        np.testing.assert_array_equal(m.samples, one.samples)
    assert many[1].peak_swing_deg.max() < many[0].peak_swing_deg.min()  # ZVD swings less


def test_early_rejection_is_a_prefix_of_the_full_forecast():
    """With early_stop the noisy runs stop once the exceedance count rules the route out; the
    peaks flown are the same common random numbers as the full forecast (a prefix)."""
    route = RouteSpec((0, 0, 1), (0.3, 0, 1), 0.8)
    kw = dict(noise=NOISE_PRESETS["assumed_inflight"], workers=0, lead_s=1.0, swing_window_s=1.0,
              settle_s=1.5, delivery_samples=1)
    full = SimulationForecaster(CONFIG, **kw).forecast(route, BEAD, 4, np.random.default_rng(3))
    limit = float(np.sort(full.peak_swing_deg)[0]) - 1e-6  # every run exceeds it
    stop = SimulationForecaster(CONFIG, early_stop=(limit, 0.05), batch=2, **kw)
    early = stop.forecast(route, BEAD, 4, np.random.default_rng(3))
    assert early.stopped_early and stop.runs == 2  # 0 exceedances allowed: one batch suffices
    np.testing.assert_array_equal(early.peak_swing_deg, full.peak_swing_deg[:2])
    assert early.p_exceed(limit) > 0.05 and full.p_exceed(limit) > 0.05  # same verdict
    assert not np.isfinite(early.delivery_time_s).any()
    never = SimulationForecaster(CONFIG, early_stop=(90.0, 0.05), batch=3, **kw)
    same = never.forecast(route, BEAD, 4, np.random.default_rng(3))
    assert not same.stopped_early
    np.testing.assert_array_equal(same.peak_swing_deg, full.peak_swing_deg)
    np.testing.assert_array_equal(same.delivery_time_s, full.delivery_time_s)
