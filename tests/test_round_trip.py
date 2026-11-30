"""The laboratory task: out to point B, hold, back to the start (``RoundTripSpec``), and the
decision layer choosing between round trips."""

import json
import math

import numpy as np
import pytest

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.decide import decide
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import MAX_TRAJECTORY_PIECES, RoundTripSpec, RouteSpec
from twin_core.decision.shaping import ShaperDesign

START, B = (0.3, -0.2, 1.5), (1.05, -0.2, 1.5)
W, Z = 6.5, 0.08


def _trip(shaper="zvd", d=1.5, hold=2.0):
    w = W if shaper != "none" else None
    return RoundTripSpec(START, B, d, shaper, w, Z if w else 0.0, 0.0, hold)


@pytest.mark.parametrize("shaper", ["none", "zv", "zvd"])
def test_reference_goes_out_holds_and_returns(shaper):
    trip = _trip(shaper)
    out, back = trip.legs
    assert trip.goal == START and trip.via == B and trip.kind == "round_trip"
    assert trip.total_duration == pytest.approx(2 * out.total_duration + 2.0)
    p, v, a = trip.reference(0.0)
    assert np.allclose(p, START) and np.allclose(v, 0) and np.allclose(a, 0)
    t_b0, t_b1 = trip.release_window
    assert t_b0 == pytest.approx(out.total_duration) and t_b1 == pytest.approx(t_b0 + 2.0)
    for t in np.linspace(t_b0, t_b1, 7):  # the whole hold is at rest at B
        p, v, a = trip.reference(t)
        assert np.allclose(p, B, atol=1e-12) and np.allclose(v, 0, atol=1e-12)
    p, v, _ = trip.reference(trip.total_duration)
    assert np.allclose(p, START, atol=1e-12) and np.allclose(v, 0, atol=1e-12)
    # mid-way through the out leg the reference is between START and B on the line
    p, _, _ = trip.reference(0.5 * out.duration)
    assert START[0] < p[0] < B[0] and p[1] == pytest.approx(START[1])
    # the back leg mirrors the out leg about the midpoint of the segment
    for s in np.linspace(0, out.total_duration, 9):
        po, _, _ = trip.reference(s)
        pb, _, _ = trip.reference(trip.back_start + s)
        assert np.allclose(po + pb, np.add(START, B), atol=1e-12)


@pytest.mark.parametrize("shaper", ["none", "zv", "zvd"])
def test_uploaded_pieces_reproduce_the_reference(shaper):
    trip = _trip(shaper)
    pieces = trip.poly4d_pieces()
    n_leg = len(trip.legs[0].poly4d_pieces())
    assert len(pieces) == 2 * n_leg + 1 <= MAX_TRAJECTORY_PIECES
    assert sum(p.duration for p in pieces) == pytest.approx(trip.total_duration)
    t0 = 0.0
    for piece in pieces:
        for u in np.linspace(0.0, piece.duration, 5):
            assert np.allclose(piece.evaluate(u), trip.reference(t0 + u)[0], atol=1e-9)
        t0 += piece.duration


def test_no_hold_piece_without_a_hold_and_peak_acceleration_is_the_legs():
    trip = _trip("zv", hold=0.0)
    assert len(trip.poly4d_pieces()) == 2 * len(trip.legs[0].poly4d_pieces())
    one_way = RouteSpec(START, B, 1.5, "zv", W, Z)
    assert peak_acceleration(trip) == pytest.approx(peak_acceleration(one_way), rel=1e-12)
    assert trip.peak_acceleration() == pytest.approx(one_way.peak_acceleration(), rel=1e-12)
    with pytest.raises(ValueError):
        RoundTripSpec(START, B, 1.5, hold_s=-1.0)
    with pytest.raises(ValueError):
        RoundTripSpec(START, B, 0.0)


class Scripted:
    """Peak swing 30/T^2 deg for plain legs, x0.5 for shaped ones; delivery = total + 1 s;
    a release swing of 3 deg; records the routes it was asked about."""

    def __init__(self):
        self.routes = []

    def forecast(self, route, belief, n_samples, rng):
        belief.sample(n_samples, rng)
        self.routes.append(route)
        k = 1.0 if route.shaper == "none" else 0.5
        peak = np.full(n_samples, k * 30.0 / route.duration**2)
        return _WithRelease(peak, np.full(n_samples, route.total_duration + 1.0),
                            peak_acceleration(route))


class _WithRelease(SwingForecast):
    @property
    def release_swing_deg(self):
        return np.full(len(self.peak_swing_deg), 3.0)


def test_decide_round_trip_picks_the_fastest_admissible_trip_and_plans_it(tmp_path):
    belief = PayloadBelief(0.006, 0.0003, 0.19, 0.004, 0.5, 0.1)
    fc = Scripted()
    d = decide(belief, START, B, fc, vehicle_mass=0.042, swing_limit_deg=15.0,
               durations=(1.0, 1.25, 1.5, 2.0), shapers=("none", "zv"),
               design=ShaperDesign("closed_loop", W, Z), n_samples=4, hold_s=2.0)
    assert all(isinstance(r, RoundTripSpec) and r.hold_s == 2.0 for r in fc.routes)
    # plain: 30/T^2 <= 15 needs T >= sqrt(2) = 1.414 -> 1.5 s; ZV: 15/T^2 <= 15 -> 1.0 s,
    # total ZV trip = 2 (1.0 + T_d/2) + 2; plain 1.5 s trip = 2 x 1.5 + 2 = 5.0 s
    half = math.pi / (W * math.sqrt(1 - Z * Z))
    zv_total = 2 * (1.0 + half) + 2.0
    assert d.go and d.route.shaper == ("zv" if zv_total < 5.0 else "none")
    assert d.settings["task"] == "round_trip" and d.settings["hold_s"] == 2.0
    s = d.summary()
    assert s["route"]["kind"] == "round_trip" and s["route"]["via"] == list(B)
    assert s["route"]["goal"] == list(START) and s["route"]["hold_s"] == 2.0
    assert s["best_admissible"]["release_swing_p50_deg"] == pytest.approx(3.0)
    plan = d.flight_plan()
    json.dumps(plan)  # the plan must be JSON
    assert len(plan["pieces"]) == len(d.route.poly4d_pieces())
    assert sum(p["duration"] for p in plan["pieces"]) == pytest.approx(d.route.total_duration)


def test_one_way_decisions_are_unchanged_by_the_option():
    belief = PayloadBelief(0.006, 0.0003, 0.19, 0.004, 0.5, 0.1)
    fc = Scripted()
    d = decide(belief, START, B, fc, vehicle_mass=0.042, durations=(1.5, 2.0), shapers=("none",),
               n_samples=2)
    assert all(type(r) is RouteSpec for r in fc.routes)
    assert d.summary()["route"]["kind"] == "one_way" and d.settings["task"] == "one_way"
    assert "via" not in d.summary()["route"]


def test_simulated_round_trip_returns_home_and_scores_the_hold():
    from twin_core.decision.forecast import SimulationForecaster
    from twin_core.lab import c1_config

    trip = RoundTripSpec((0.0, 0.0, 1.5), (0.5, 0.0, 1.5), 1.5, hold_s=1.0)
    belief = PayloadBelief(0.009, 0.0, 0.17, 0.0, 0.5, 0.0)
    fc = SimulationForecaster(c1_config(), noise=None, workers=0, settle_s=6.0)
    f = fc.forecast(trip, belief, 1, np.random.default_rng(0))
    # noise-free: the bead swings on both legs, is calmer during the hold than at the peak,
    # and settles back home (finite delivery time, after the trip has ended)
    assert 1.0 < f.peak_swing_deg[0] < 30.0
    assert f.release_swing_deg is not None and 0.0 <= f.release_swing_deg[0] <= f.peak_swing_deg[0]
    assert trip.total_duration < f.delivery_time_s[0] < trip.total_duration + 6.0
