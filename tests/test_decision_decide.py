"""GO / NO-GO and route choice (proposal Eqs. gonogo and timing), checked against a fake
forecaster whose answers are derived by hand, plus the thrust margin and the flight plan."""

import json
import math

import numpy as np
import pytest

from twin_core.decision.api import Forecaster, PayloadBelief, SwingForecast
from twin_core.decision.decide import (
    F_MAX_N,
    ThrustMargin,
    decide,
    mean_belief,
    thrust_margin,
)
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RouteSpec
from twin_core.decision.shaping import ShaperDesign

G = 9.81
DESIGN = ShaperDesign("free_support", 7.0, 0.1)
HALF = math.pi / (7.0 * math.sqrt(1 - 0.1**2))  # ZV delay = half the damped period
START, GOAL = (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)
LIGHT = PayloadBelief(0.006, 0.0003, 0.30, 0.003, 0.15, 0.04)  # passes the thrust margin
HEAVY = PayloadBelief(0.012, 0.0003, 0.25, 0.0025, 0.2, 0.05)  # the nominal bead: does not


class FakeForecaster:
    """Peak swing = K_shaper * scale / T^2 deg + noise_deg * z (z ~ N(0,1), drawn after the
    belief samples); delivery = total duration + a shaper-dependent settling time."""

    K = {"none": 1.0, "zv": 0.6, "zvd": 0.4}
    SETTLE = {"none": 1.2, "zv": 0.4, "zvd": 0.1}

    def __init__(self, noise_deg=0.0, scale=40.0):
        self.noise_deg, self.scale = noise_deg, scale
        self.calls = []

    def base(self, route):
        return self.K[route.shaper] * self.scale / route.duration**2

    def forecast(self, route, belief, n_samples, rng):
        s = belief.sample(n_samples, rng)
        z = rng.standard_normal(n_samples)
        self.calls.append((route, s, z))
        peak = self.base(route) + self.noise_deg * z
        deliv = np.full(n_samples, route.total_duration + self.SETTLE[route.shaper])
        return SwingForecast(peak, deliv, peak_acceleration(route))


# ---------------------------------------------------------------- thrust margin (Eq. gonogo)
def test_thrust_margin_is_the_proposal_equation():
    # 12 g bead on the 47 g drone, sigma 0.3 g: (47 + 12 + 0.6) g = 59.6 g -> 0.584676 N
    tm = ThrustMargin(0.047, 0.012, 0.0003)
    assert F_MAX_N == pytest.approx(0.8)
    assert tm.thrust_to_weight == pytest.approx(0.8 / (0.0596 * G), rel=1e-12)
    assert tm.thrust_to_weight == pytest.approx(1.3683, abs=1e-4) and not tm.ok
    # without the 2 sigma term this is the WORKLOG's 1.38
    assert ThrustMargin(0.047, 0.012, 0.0).thrust_to_weight == pytest.approx(1.382, abs=1e-3)
    # 6 g passes: (47 + 6 + 0.6) g -> n = 1.5214
    assert ThrustMargin(0.047, 0.006, 0.0003).ok
    # the boundary: F_max / (n_min g) - m_q - 2 sigma = 54.366 - 47 - 0.6 = 6.766 g
    assert tm.max_payload_mass == pytest.approx(0.8 / (1.5 * G) - 0.047 - 0.0006, rel=1e-12)
    assert ThrustMargin(0.047, 0.00676, 0.0003).ok
    assert not ThrustMargin(0.047, 0.00678, 0.0003).ok
    # the proposal's own example: 12 g on a 40 g vehicle gives n = 1.57 (Sec. 2.1)
    assert ThrustMargin(0.040, 0.012, 0.0).thrust_to_weight == pytest.approx(1.568, abs=1e-3)
    assert thrust_margin(0.047, HEAVY).ok is False and thrust_margin(0.047, LIGHT).ok is True


# ---------------------------------------------------------------- route choice
def test_fastest_admissible_route_is_chosen():
    """Noise-free fake: unshaped needs T >= 1.633 (swing) and T >= 1.94 (|a| <= 2), so T = 2.0,
    delivery 3.2 s; ZV needs T >= 1.265 -> 1.5, delivery 1.5 + HALF + 0.4 = 2.351 s; ZVD needs
    T >= 1.033 -> 1.25, delivery 1.25 + 2 HALF + 0.1 = 2.252 s, the fastest."""
    f = FakeForecaster()
    d = decide(LIGHT, START, GOAL, f, vehicle_mass=0.047, design=DESIGN, n_samples=8)
    assert d.go and d.route.shaper == "zvd" and d.route.duration == 1.25
    assert d.expected_delivery_s == pytest.approx(1.25 + 2 * HALF + 0.1, abs=1e-9)
    assert d.route.omega_n == 7.0 and d.route.zeta == 0.1
    t = d.table()
    best_by_shaper = t[t.admissible].sort_values("expected_delivery_s").groupby("shaper").first()
    assert best_by_shaper.loc["none", "duration_s"] == 2.0
    assert best_by_shaper.loc["zv", "duration_s"] == 1.5
    assert best_by_shaper.loc["none", "expected_delivery_s"] == pytest.approx(3.2)
    # the unshaped 1.75 s move is swing-safe but too aggressive: never forecast
    row = t[(t.shaper == "none") & (t.duration_s == 1.75)].iloc[0]
    assert not row.accel_ok and not row.evaluated and "a_max" in row.reason
    assert int(t.chosen.sum()) == 1
    assert all(c[0].peak_acceleration() <= 2.0 for c in f.calls)  # accel filter before forecast


def test_chance_constraint_uses_the_forecast_distribution():
    """4 deg noise: 95 % needs base + 4 x 1.645 <= 15, i.e. base <= 8.42 deg. ZVD at 1.25 s
    (10.24 deg, P(exceed) ~ 0.12) fails; ZVD at 1.5 s (7.11 deg, ~0.02) passes and delivers in
    1.5 + 2 HALF + 0.1 = 2.502 s, before ZV at 1.75 s (2.601 s) and unshaped at 2.25 s (3.45 s)."""
    f = FakeForecaster(noise_deg=4.0)
    d = decide(LIGHT, START, GOAL, f, vehicle_mass=0.047, design=DESIGN, n_samples=400, seed=3)
    intermediate = 0
    for c in d.candidates:
        if not c.evaluated:
            continue
        expected = float(np.mean(c.forecast.peak_swing_deg > 15.0))
        assert c.p_exceed == expected
        assert c.admissible == (expected <= 0.05)
        intermediate += 0.05 < expected < 0.95
        if not c.admissible:
            assert "P(peak swing > 15 deg)" in c.reason
    assert intermediate >= 3  # the constraint is really exercised
    assert d.route.shaper == "zvd" and d.route.duration == 1.5
    assert d.expected_delivery_s == pytest.approx(1.5 + 2 * HALF + 0.1, abs=1e-9)
    assert d.p_exceed <= 0.05


def test_common_random_numbers_across_candidates():
    f = FakeForecaster(noise_deg=2.0)
    decide(LIGHT, START, GOAL, f, vehicle_mass=0.047, design=DESIGN, n_samples=16, seed=11)
    _, s0, z0 = f.calls[0]
    assert len(f.calls) > 10
    for _, s, z in f.calls[1:]:
        np.testing.assert_array_equal(s, s0)
        np.testing.assert_array_equal(z, z0)


def test_no_admissible_route_is_no_go():
    # the gentlest candidate (ZVD, 4 s) peaks at 0.4 * 40 / 16 = 1.0 deg > 0.5 deg
    d = decide(LIGHT, START, GOAL, FakeForecaster(), vehicle_mass=0.047, design=DESIGN,
               swing_limit_deg=0.5, n_samples=4)
    assert not d.go and d.route is None and d.best is None and d.flight_plan() is None
    assert any(r.startswith("no admissible route") for r in d.reasons)


def test_thrust_no_go_is_reported_and_never_flown():
    f = FakeForecaster()
    d = decide(HEAVY, START, GOAL, f, vehicle_mass=0.047, design=DESIGN, n_samples=4)
    assert not d.go and d.route is None and d.flight_plan() is None
    assert d.reasons[0].startswith("thrust margin") and "1.368" in d.reasons[0]
    assert d.best is not None and d.best.route.shaper == "zvd"  # shown, not flown
    assert d.summary()["best_admissible"]["shaper"] == "zvd"
    f2 = FakeForecaster()
    d2 = decide(HEAVY, START, GOAL, f2, vehicle_mass=0.047, design=DESIGN, n_samples=4,
                evaluate_when_no_go=False)
    assert not f2.calls and not d2.go
    assert d2.reasons[1] == "routes not evaluated (NO-GO on the thrust margin)"
    # relaxing n_min (a parameter, e.g. after weighing a lighter drone) turns it into a GO
    assert decide(HEAVY, START, GOAL, FakeForecaster(), vehicle_mass=0.047, design=DESIGN,
                  n_samples=4, n_min=1.3).go


def test_screened_search_finds_the_same_route_with_fewer_forecasts():
    """scale 64: the acceleration-feasible moves unshaped 2.0 s (16 deg), ZV 1.5 s (17.1 deg)
    and ZVD 1.25 s (16.4 deg) are nominally over the limit and get screened out."""
    full, scr = FakeForecaster(2.0, 64.0), FakeForecaster(2.0, 64.0)
    a = decide(LIGHT, START, GOAL, full, vehicle_mass=0.047, design=DESIGN, n_samples=200)
    b = decide(LIGHT, START, GOAL, scr, vehicle_mass=0.047, design=DESIGN, n_samples=200,
               screen=FakeForecaster(0.0, 64.0))
    assert (b.route.shaper, b.route.duration) == (a.route.shaper, a.route.duration)
    assert b.p_exceed == a.p_exceed and b.expected_delivery_s == a.expected_delivery_s
    assert len(scr.calls) < len(full.calls) / 2
    t = b.table()
    assert t.reason.str.startswith("screened out").any()
    assert t.reason.str.startswith("not forecast").any()


def test_mean_belief_and_default_design():
    m = mean_belief(LIGHT)
    s = m.sample(5, np.random.default_rng(0))
    np.testing.assert_allclose(s, [[0.006, 0.30, 0.15]] * 5)
    d = decide(LIGHT, START, GOAL, FakeForecaster(), vehicle_mass=0.047, n_samples=2)
    w = math.sqrt(G * (1 + 0.006 / 0.047) / 0.30)
    assert d.design.method == "free_support" and d.design.omega_n == pytest.approx(w)
    assert d.design.zeta == pytest.approx(0.15 / (2 * w))


def test_flight_plan_is_the_route_as_poly4d_pieces():
    d = decide(LIGHT, START, GOAL, FakeForecaster(), vehicle_mass=0.047, design=DESIGN,
               n_samples=2)
    plan = json.loads(json.dumps(d.flight_plan()))  # JSON-serialisable
    assert plan["format"] == "swingtwin.flight_plan/1" and plan["decision"]["go"]
    route = RouteSpec(**{k: plan["decision"]["route"][k] for k in ("start", "goal")},
                      duration=plan["decision"]["route"]["duration_s"],
                      shaper=plan["decision"]["route"]["shaper"],
                      omega_n=plan["decision"]["route"]["omega_n_rad_s"],
                      zeta=plan["decision"]["route"]["zeta"])
    t0 = 0.0
    P = np.polynomial.polynomial
    for piece in plan["pieces"]:
        for u in np.linspace(0, piece["duration"], 5):
            pos = [P.polyval(u, piece[a]) for a in ("x", "y", "z")]
            np.testing.assert_allclose(pos, route.reference(t0 + u)[0], atol=1e-9)
        t0 += piece["duration"]
    assert 1 <= len(plan["pieces"]) <= 31


def test_any_object_with_forecast_is_accepted():
    class Bare:  # not derived from anything: decide() relies only on the protocol
        def forecast(self, route, belief, n_samples, rng):
            return SwingForecast(np.full(n_samples, 3.0), np.full(n_samples, 2.0 + route.duration),
                                 peak_acceleration(route))

    assert isinstance(Bare(), Forecaster)
    d = decide(LIGHT, START, GOAL, Bare(), vehicle_mass=0.047, shapers=("none",), n_samples=3,
               durations=(1.5, 2.0, 2.5))
    assert d.go and d.route.duration == 2.0  # 1.5 s breaks a_max; 2.0 delivers first
    with pytest.raises(ValueError):
        decide(LIGHT, START, GOAL, Bare(), vehicle_mass=0.047, confidence=0.3)


def test_independent_confirmation_removes_a_lucky_candidate():
    """The fastest candidate (ZVD 1.25 s) looks safe on the selection samples but not on the
    independent confirmation samples: it is rejected and the next one (ZV 1.5 s) is chosen, with
    the confirmation estimate reported."""

    class Lucky(FakeForecaster):
        def forecast(self, route, belief, n_samples, rng):
            first = rng.random()  # depends on the seed: selection and confirmation differ
            self.calls.append((route, n_samples, first))
            unlucky = route.shaper == "zvd" and route.duration == 1.25 and n_samples == 50
            peak = np.full(n_samples, 16.0 if unlucky else self.base(route))
            deliv = np.full(n_samples, route.total_duration + self.SETTLE[route.shaper])
            return SwingForecast(peak, deliv, peak_acceleration(route))

    f = Lucky()
    d = decide(LIGHT, START, GOAL, f, vehicle_mass=0.047, design=DESIGN, n_samples=8,
               confirm_samples=50)
    assert d.go and (d.route.shaper, d.route.duration) == ("zv", 1.5)
    lucky = next(c for c in d.candidates if c.route.shaper == "zvd" and c.route.duration == 1.25)
    assert not lucky.admissible and lucky.reason.startswith("failed confirmation")
    assert lucky.p_exceed == 0.0 and lucky.confirm_p_exceed == 1.0
    assert d.p_exceed == d.best.confirm_p_exceed == 0.0
    sel = [c for c in f.calls if c[1] == 8][0][2]
    conf = [c for c in f.calls if c[1] == 50][0][2]
    assert sel != conf  # independent samples
    confirmed = {c[0] for c in f.calls if c[1] == 50}
    assert confirmed and all(f.base(r) <= 15.0 for r in confirmed)  # only those that passed


def test_confirmation_stopped_early_says_how_many_samples_were_flown():
    """An exact forecaster stops the confirmation once the limit can no longer be met; the reason
    must then name the samples actually flown, not the requested number."""
    from twin_core.decision.forecast import SimulationForecast

    class Stopped(FakeForecaster):
        def forecast(self, route, belief, n_samples, rng):
            if route.shaper == "zvd" and route.duration == 1.25 and n_samples == 50:
                peak = np.r_[np.full(3, 16.0), np.full(9, 5.0)]  # 3 of the first 12 exceed
                return SimulationForecast(peak, np.array([math.inf]), peak_acceleration(route),
                                          stopped_early=True)
            return super().forecast(route, belief, n_samples, rng)

    d = decide(LIGHT, START, GOAL, Stopped(), vehicle_mass=0.047, design=DESIGN, n_samples=8,
               confirm_samples=50)
    c = next(c for c in d.candidates if c.route.shaper == "zvd" and c.route.duration == 1.25)
    assert not c.admissible and c.confirm_p_exceed == 0.25
    assert "the first 12 of 50 independent samples" in c.reason


class Truth(FakeForecaster):
    """The exact forecaster stand-in: ZVD in 1.25 s really swings 16 deg."""

    def base(self, route):
        if route.shaper == "zvd" and route.duration == 1.25:
            return 16.0
        return super().base(route)


class Fast(FakeForecaster):
    """A surrogate stand-in: under-predicts ZVD 1.25 s (10.24 deg) and flags every ZV sample as
    outside its training box."""

    def forecast(self, route, belief, n_samples, rng):
        f = super().forecast(route, belief, n_samples, rng)
        return SimpleForecast(f.peak_swing_deg, f.delivery_time_s, f.peak_accel_mps2,
                              np.full(n_samples, route.shaper == "zv"))


class SimpleForecast(SwingForecast):
    def __init__(self, peak, delivery, accel, out_of_domain):
        object.__setattr__(self, "peak_swing_deg", peak)
        object.__setattr__(self, "delivery_time_s", delivery)
        object.__setattr__(self, "peak_accel_mps2", accel)
        object.__setattr__(self, "out_of_domain", out_of_domain)


def test_fast_forecaster_is_rechecked_by_the_exact_one():
    """Surrogate path: out-of-domain candidates are forecast exactly (fallback), and the
    candidate about to be chosen is re-checked exactly; the under-predicted ZVD 1.25 s fails the
    exact check, so ZV 1.5 s (forecast and confirmed exactly) is chosen."""
    fast, exact = Fast(), Truth()
    d = decide(LIGHT, START, GOAL, fast, vehicle_mass=0.047, design=DESIGN, n_samples=8,
               confirm_samples=50, confirm_forecaster=exact, fallback=exact)
    assert d.go and (d.route.shaper, d.route.duration) == ("zv", 1.5)
    for c in d.candidates:
        if c.evaluated:
            assert c.used_fallback == (c.route.shaper == "zv")
    zvd = next(c for c in d.candidates if c.route.shaper == "zvd" and c.route.duration == 1.25)
    assert zvd.p_exceed == 0.0 and zvd.confirm_p_exceed == 1.0 and not zvd.admissible
    assert [c[0] for c in exact.calls if len(c[1]) == 50] == [zvd.route, d.route]  # 2 checks
    assert all(len(c[1]) == 8 for c in fast.calls)  # the fast model never confirms
    assert d.settings["confirm_forecaster"] == "Truth" and d.settings["fallback"] == "Truth"
