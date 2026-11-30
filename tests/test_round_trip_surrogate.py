"""The round-trip surrogate of the lab task (``twin_core.surrogate.round_trip``): input mapping,
domain flags, the forecaster contract, and a fit on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from twin_core.decision.api import PayloadBelief
from twin_core.decision.routes import RoundTripSpec, RouteSpec
from twin_core.surrogate import round_trip as rt

MQ = 0.042


def test_route_and_inputs_are_inverse():
    x = [0.009, 0.17, 0.6, 0.75, 1.5, 1.05, 0.1]
    r = rt.route_from_inputs("zvd", x, MQ)
    assert isinstance(r, RoundTripSpec) and r.hold_s == rt.HOLD_S and r.start[2] == rt.HEIGHT_M
    assert r.via == pytest.approx((0.75, 0.0, 1.5)) and r.duration == 1.5
    assert r.omega_n == pytest.approx(1.05 * float(rt.omega_free(0.009, 0.17, MQ)))
    back = rt.inputs_from_route(r, np.array([[0.009, 0.17, 0.6]]), MQ)
    assert np.allclose(back[0], x)
    plain = rt.route_from_inputs("none", x[:5], MQ)
    assert plain.shaper == "none" and rt.inputs_from_route(plain, np.array([x[:3]]), MQ).shape == (1, 5)


def test_design_covers_the_box_per_shaper():
    cases = rt.design(20, 30, seed=1)
    df = pd.DataFrame(cases)
    assert (df.shaper == "none").sum() == 20 and (df.shaper == "zvd").sum() == 30
    for k, (lo, hi) in rt.BOUNDS.items():
        v = df[k].dropna()
        assert v.min() >= lo and v.max() <= hi
    assert df.case_id.is_unique


def _synthetic(n=60, seed=0):
    """Rows with a smooth known answer: peak = 30 (1 - exp(-1/T)) (1 + 20 m), home = 2T + 2.5."""
    rng = np.random.default_rng(seed)
    rows = []
    for shaper in ("none", "zv", "zvd"):
        names = rt.input_names(shaper)
        lo = np.array([rt.BOUNDS[k][0] for k in names])
        hi = np.array([rt.BOUNDS[k][1] for k in names])
        for i in range(n):
            v = dict(zip(names, lo + (hi - lo) * rng.random(len(names))))
            T = v["leg_time_s"]
            rows.append({"case_id": f"{shaper}-{i}", "shaper": shaper, **v,
                         "added_peak_deg": 30 * (1 - np.exp(-1 / T)) * (1 + 20 * v["mass_kg"]),
                         "back_home_s": 2 * T + 2.5})
    return pd.DataFrame(rows)


def test_fit_predict_and_forecaster_contract():
    s = rt.RoundTripSurrogate.fit(_synthetic(), MQ, n_restarts=0)
    trip = RoundTripSpec((0, 0, 1.5), (0.75, 0, 1.5), 2.0, "zv", 8.0, 0.1, hold_s=2.0)
    belief = PayloadBelief(0.009, 0.0, 0.17, 0.0, 0.5, 0.0)
    f = rt.RoundTripSurrogateForecaster(s).forecast(trip, belief, 64, np.random.default_rng(3))
    truth = 30 * (1 - np.exp(-1 / 2.0)) * (1 + 20 * 0.009)
    assert np.median(f.peak_swing_deg) == pytest.approx(truth, rel=0.08)
    assert np.median(f.delivery_time_s) == pytest.approx(2 * 2.0 + 2.5, abs=0.3)
    assert not f.out_of_domain.any() and f.peak_accel_mps2 > 0
    # same seed, same answer (common random numbers)
    g = rt.RoundTripSurrogateForecaster(s).forecast(trip, belief, 64, np.random.default_rng(3))
    assert np.array_equal(f.peak_swing_deg, g.peak_swing_deg)
    # a 15 g bead is outside the box: flagged, so decide() hands the candidate to the exact model
    heavy = PayloadBelief(0.015, 0.0, 0.17, 0.0, 0.5, 0.0)
    assert rt.RoundTripSurrogateForecaster(s).forecast(trip, heavy, 8, np.random.default_rng(0)) \
        .out_of_domain.all()
    with pytest.raises(ValueError):
        rt.RoundTripSurrogateForecaster(s).forecast(RouteSpec((0, 0, 1.5), (0.75, 0, 1.5), 2.0),
                                                    belief, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):  # another hold time is outside what was learned
        rt.RoundTripSurrogateForecaster(s).forecast(
            RoundTripSpec((0, 0, 1.5), (0.75, 0, 1.5), 2.0, hold_s=1.0), belief, 4,
            np.random.default_rng(0))


def test_save_and_load(tmp_path):
    s = rt.RoundTripSurrogate.fit(_synthetic(30), MQ, n_restarts=0)
    s.save(tmp_path / "m.pkl")
    t = rt.RoundTripSurrogate.load(tmp_path / "m.pkl")
    X = np.array([[0.009, 0.17, 0.5, 0.75, 2.0]])
    assert np.allclose(s.predict("none", X)[0], t.predict("none", X)[0])
