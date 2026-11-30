"""The live twin of a laboratory trip (``twin_core.live_trip``): timeline, guard rules, forecast
band, and the dashboard drawing."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.api import PayloadBelief
from twin_core.decision.routes import RoundTripSpec, RouteSpec
from twin_core.live_trip import TripGuard, TripTimeline, axis_of, forecast_band

ROOT = Path(__file__).resolve().parents[1]
TRIP = RoundTripSpec((1.0, -0.5, 1.5), (1.0, 0.25, 1.5), 1.5, hold_s=2.0)


def test_timeline_phases_of_a_round_trip_and_a_one_way_move():
    tl = TripTimeline.of(TRIP, 100.0)
    assert tl.out_end == pytest.approx(1.5) and tl.back_start == pytest.approx(3.5)
    assert tl.end == pytest.approx(5.0)
    assert [tl.phase(100 + s) for s in (-0.1, 0.0, 1.49, 1.5, 3.49, 3.5, 4.99, 5.0)] == \
        ["before", "out", "out", "hold", "hold", "back", "back", "after"]
    one = TripTimeline.of(RouteSpec((0, 0, 1), (1, 0, 1), 2.0), 0.0)
    assert (one.out_end, one.back_start, one.end) == (2.0, 2.0, 2.0)
    s, u = axis_of(TRIP)
    assert np.allclose(s, [1.0, -0.5]) and np.allclose(u, [0.0, 1.0])


def test_guard_rules():
    g = TripGuard(limit_deg=15.0, ambient_min_s=5.0)
    # needs a settled estimate, acts only in the legs
    assert g.check(0.0, "out", 20.0, tracking_s=0.5, latency_s=0.01) is None
    assert g.why == "estimate settling"
    assert g.check(0.0, "hold", 20.0, 3.0, 0.01) is None and "legs only" in g.why
    assert g.check(0.0, "out", 20.0, 3.0, 0.5) is None and g.why == "estimate too old"
    assert g.check(0.0, "out", 14.0, 3.0, 0.01) is None and g.armed  # armed, below the limit
    act = g.check(1.0, "out", 16.0, 3.0, 0.01)
    assert act == {"t": 1.0, "phase": "out", "metric_deg": 16.0, "limit_deg": 15.0}
    assert g.check(2.0, "back", 30.0, 3.0, 0.01) is None and g.why.startswith("acted")  # once
    # inactive when the limit is not above the ambient swing of the hover
    h = TripGuard(limit_deg=15.0, ambient_min_s=5.0)
    for k in range(61):
        h.note_ambient(0.1 * k, 16.0 + (k % 3))
    assert h.ambient_deg > 15.0
    assert h.check(7.0, "out", 25.0, 3.0, 0.01) is None and h.why.startswith("inactive")
    assert g.slow_duration(0.3) == 1.5 and g.slow_duration(1.2) == pytest.approx(2.4)


def test_forecast_band_brackets_its_runs_and_follows_the_trip():
    from twin_core.lab import c1_config
    belief = PayloadBelief(0.009, 0.0004, 0.17, 0.003, 0.6, 0.1)
    trip = RoundTripSpec((0.0, 0.0, 1.5), (0.5, 0.0, 1.5), 1.25, hold_s=1.0)
    b = forecast_band(c1_config(), trip, belief, limit_deg=10.0, n_runs=4, workers=0,
                      lead_s=1.0, settle_s=1.0)
    t = np.array(b.t)
    assert t[0] == pytest.approx(-1.0) and t[-1] == pytest.approx(trip.total_duration + 1.0)
    assert np.all(np.array(b.swing_p05) <= np.array(b.swing_p95) + 1e-12)
    al = np.array(b.along_p50)
    hold = (t > trip.release_window[0] + 0.5) & (t < trip.release_window[1])
    assert abs(al[0]) < 0.02 and np.all(np.abs(al[hold] - 0.5) < 0.05)  # at B during the hold
    assert abs(al[-1]) < 0.05  # back home
    assert 0.0 <= b.p_exceed <= 1.0 and b.n_runs == 4 and b.peak_p95_deg >= b.peak_p50_deg


def test_dashboard_snapshot_renders(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "live_dashboard", ROOT / "experiments" / "flight_scripts" / "live_dashboard.py")
    dash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dash)
    t = np.arange(-6.0, 9.0, 0.03)
    ref = np.interp(t, [0, 1.5, 3.5, 5.0], [0, 0.75, 0.75, 0], left=0, right=0)
    path = np.interp(t - 0.3, [0, 1.5, 3.5, 5.0], [0, 0.75, 0.75, 0], left=0, right=0)
    base = 7 + 2.5 * np.sin(2 * np.pi * 1.2 * t) * np.exp(-0.05 * np.abs(t))
    bump = 6 * np.exp(-((t - 1.6) / 0.6) ** 2) + 5 * np.exp(-((t - 5.1) / 0.6) ** 2)
    band = {"t": t.tolist(), "swing_p05": (3 + 0.6 * bump).tolist(),
            "swing_p50": (6.5 + bump).tolist(), "swing_p95": (11 + 1.3 * bump).tolist(),
            "along_p50": path.tolist(), "peak_p95_deg": 19.4}
    phase = np.where(t < 0, "before", np.where(t < 1.5, "out", np.where(t < 3.5, "hold",
                                                                          np.where(t < 5, "back", "after"))))
    msgs = [{"type": "setup", "limit_deg": 25.0, "axis_u": [1.0, 0.0], "band": band,
             "timeline": {"out_end": 1.5, "back_start": 3.5, "end": 5.0},
             "subtitle": "Crazyflie 2.1 Brushless  ·  identified bead 8.1 g on 0.163 m  ·  "
                         "round trip 0.75 m, hold 2 s",
             "decision": {"go": True, "rows": [("Route", "ZV-shaped legs, 1.5 s"),
                                               ("P(swing > 25°)", "0.031  (≤ 0.05)"),
                                               ("Expected trip time", "6.2 s"),
                                               ("Swing at B, median", "6.8°"),
                                               ("Rotor-wake forcing q", "3.31"),
                                               ("Thrust-to-weight", "1.62")]}},
            {"type": "trip_start", "t0": 50.0}]
    rng = np.random.default_rng(0)
    for k, s in enumerate(t):
        a = 0.8 * math.sin(2 * np.pi * 1.2 * s)
        msgs.append({"type": "sample", "t": 50.0 + s, "phase": str(phase[k]),
                     "status": "tracking", "swing_deg": float(base[k] + bump[k]),
                     "sigma_deg": 0.8, "acc_x": a + 0.05 * rng.standard_normal(),
                     "acc_x_pred": 0.93 * a, "acc_y": 0.0, "acc_y_pred": 0.0,
                     "along_m": float(path[k]), "along_ref_m": float(ref[k]), "z": 1.5,
                     "guard": "armed", "nis_consistent": True, "latency_p95_ms": 2.1,
                     "ambient_deg": 14.2})
    out = tmp_path / "dash.png"
    dash.render_png(msgs, out)
    assert out.stat().st_size > 50_000
    msgs.append({"type": "guard", "t": 51.2, "phase": "out", "metric_deg": 26.1, "limit_deg": 25.0})
    dash.render_png(msgs, tmp_path / "dash_guard.png")
    assert (tmp_path / "dash_guard.png").stat().st_size > 50_000
