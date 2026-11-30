"""The return-arrow flight script: a GO flight plan from ``decide`` is uploaded and flown on the
virtual Crazyflie through the cflib API (one-way move and the laboratory round trip, relative to
the take-off spot, with the live twin and the swing guard); a NO-GO plan is refused."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.decide import decide
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import RoundTripSpec
from twin_core.decision.shaping import ShaperDesign
from twin_core.estimation import LiveParams
from twin_core.sim.cflib_facade import open_sim_link

ROOT = Path(__file__).resolve().parents[1]


def _script(name="fly_route"):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "experiments" / "flight_scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Calm:
    def forecast(self, route, belief, n_samples, rng):
        return SwingForecast(np.full(n_samples, 5.0), np.full(n_samples, route.total_duration + 1),
                             peak_acceleration(route))


def _plan(tmp_path, belief, hold_s=None, goal=(0.8, 0.3, 1.0), start=(0.0, 0.0, 1.0),
          limit=15.0):
    d = decide(belief, start, goal, Calm(), vehicle_mass=0.047,
               shapers=("zvd",), design=ShaperDesign("closed_loop", 6.0, 0.09), n_samples=2,
               durations=(1.5, 2.0), hold_s=hold_s, swing_limit_deg=limit)
    path = tmp_path / "plan.json"
    plan = d.flight_plan() if d.go else {"format": "swingtwin.flight_plan/1",
                                         "decision": d.summary(), "pieces": []}
    path.write_text(json.dumps(plan))
    return d, path


def _fly(fr, plan, sim_payload=None, factory=None, settle_s=8.0):
    from twin_core.sim.cflib_facade import MemoryElement, Poly4D

    scf, LogConfig, sleep = open_sim_link("sim://cf21bl")
    sim = scf.cf.sim
    if sim_payload is not None:
        from dataclasses import replace
        p = sim.config.payload
        sim.set_payload(replace(p, mass=sim_payload[0], cable_length=sim_payload[1]))
    truth = []
    sim.listeners.append(lambda s: truth.append((s.t, *s.x[:3])) if s.tick % 10 == 0 else None)
    book = fr.Logbook()
    with scf:
        info = fr.fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan, book,
                      settle_s=settle_s, hold_after_s=3.0, twin_factory=factory)
    return sim, book, info, np.array([r[0] for r in truth]), np.array([r[1:] for r in truth])


def test_go_plan_is_uploaded_and_flown(tmp_path):
    fr = _script()
    d, path = _plan(tmp_path, PayloadBelief(0.0065, 0.0003, 0.3, 0.003, 0.17, 0.05))
    assert d.go
    plan = fr.load_plan(path)
    sim, book, info, t, pos = _fly(fr, plan)
    kinds = [c["type"] for c in sim.command_log]
    assert kinds.index("define_trajectory") < kinds.index("arm") < kinds.index("start_trajectory")
    assert all(c["result"] is True for c in sim.command_log if c["type"] == "mem_write")
    start = next(c for c in sim.command_log if c["type"] == "start_trajectory")
    assert start["result"] == 0
    t_end = start["t_cf_ms"] / 1000 + d.route.total_duration + 2.0  # just before landing
    np.testing.assert_allclose(pos[np.argmin(np.abs(t - t_end))], [0.8, 0.3, 1.0], atol=0.03)
    assert pos[-1][2] < 0.1  # landed
    assert all(len(rows) > 100 for rows in book.rows.values())  # 100 Hz logs recorded


def test_no_go_plan_is_refused(tmp_path):
    fr = _script()
    d, path = _plan(tmp_path, PayloadBelief(0.012, 0.0003, 0.25, 0.0025, 0.13, 0.03))
    assert not d.go and d.flight_plan() is None
    with pytest.raises(SystemExit, match="NO-GO"):
        fr.load_plan(path)


def test_route_is_moved_to_the_take_off_spot_and_checked():
    fr = _script()
    plan = {"decision": {"route": {"kind": "round_trip", "start": [0.0, 0.0, 1.5],
                                   "via": [0.75, 0.0, 1.5], "goal": [0.0, 0.0, 1.5],
                                   "duration_s": 1.5, "shaper": "none", "omega_n_rad_s": None,
                                   "zeta": 0.0, "yaw_rad": 0.0, "hold_s": 2.0}}}
    r = fr.route_of(plan, 1.2, -0.4)
    assert isinstance(r, RoundTripSpec)
    assert r.start == (1.2, -0.4, 1.5) and r.via == pytest.approx((1.95, -0.4, 1.5))
    ok = fr.check_inside(r, 1.2, -0.4, 0.9)
    assert ok["max_xy_m"] == pytest.approx(0.75, abs=1e-6) and ok["min_z_m"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="take-off spot"):
        fr.check_inside(r, 0.0, 0.0, 0.0)  # flown from somewhere else: would leave the zone
    with pytest.raises(ValueError, match="above the take-off"):
        fr.check_inside(r, 1.2, -0.4, 1.3)  # box top too close below the route


def _live_plan(plan, limit, mass, length):
    params = LiveParams(length=length, damping=0.3, mass_ratio=mass / 0.047, biases=(0.0, 0.0),
                        process_noise=0.4, measurement_noise_std=0.02)
    plan = dict(plan)
    plan["live"] = {"params": params.to_dict(), "band": None, "wake_q": 0.0}
    plan["decision"] = dict(plan["decision"])
    plan["decision"]["settings"] = dict(plan["decision"]["settings"], swing_limit_deg=limit)
    return plan


def test_round_trip_flown_from_the_take_off_spot_with_the_live_twin(tmp_path):
    fr = _script()
    belief = PayloadBelief(0.0065, 0.0003, 0.3, 0.003, 0.17, 0.05)
    d, path = _plan(tmp_path, belief, hold_s=1.5, goal=(0.6, 0.0, 1.0))
    plan = _live_plan(fr.load_plan(path), 40.0, 0.0065, 0.30)
    msgs = []
    factory = fr.live_twin_factory(plan, publish=msgs.append)
    # 12 s settle: the guard needs >= 5 s of steady hover to measure the ambient swing
    sim, book, info, t, pos = _fly(fr, plan, (0.0065, 0.30), factory, settle_s=12.0)
    route = info["route"]
    assert isinstance(route, RoundTripSpec) and info["guard_action"] is None
    t0 = info["trip_t0_cf_s"]
    at_b = pos[np.argmin(np.abs(t - (t0 + np.mean(route.release_window))))]
    np.testing.assert_allclose(at_b, [0.6, 0.0, 1.0], atol=0.04)
    home = pos[np.argmin(np.abs(t - (t0 + route.total_duration + 2.0)))]
    np.testing.assert_allclose(home, [0.0, 0.0, 1.0], atol=0.04)
    twin = info["twin"]
    fr_ = twin.frame()
    trip = fr_[(fr_.index >= t0) & (fr_.index <= t0 + route.total_duration)]
    assert (trip.status == "tracking").mean() > 0.95  # tracked the whole trip from the telemetry
    assert set(trip.phase) == {"out", "hold", "back"}
    assert trip.swing_deg.max() > 2.0 and np.isfinite(trip.acc_x_pred).mean() > 0.9
    err = (trip.along_m - trip.along_ref_m).abs()
    # the firmware PID trails a moving reference by ~0.3-0.4 s (up to ~25 cm on these legs; the
    # twin's forecast path contains that lag); at rest it sits on the reference
    assert err.max() < 0.35 and err[trip.phase == "hold"].iloc[-20:].median() < 0.03
    kinds = [m["type"] for m in msgs]
    assert kinds[0] == "setup" and "trip_start" in kinds and kinds.count("sample") > 100
    assert twin.guard.ambient_deg is not None  # measured in the hover before the trip


def test_guard_slows_the_rest_of_the_trip_when_the_swing_exceeds_the_limit(tmp_path):
    fr = _script()
    belief = PayloadBelief(0.0065, 0.0003, 0.3, 0.003, 0.17, 0.05)
    d, path = _plan(tmp_path, belief, hold_s=1.0, goal=(0.6, 0.0, 1.0))
    plan = _live_plan(fr.load_plan(path), 4.0, 0.0065, 0.30)  # a limit the trip will exceed
    sim, book, info, t, pos = _fly(fr, plan, (0.0065, 0.30), fr.live_twin_factory(plan))
    act = info["guard_action"]
    assert act is not None and act["action"] == "slow" and act["metric_deg"] > 4.0
    twin_moves = [c for c in sim.command_log if c.get("type") == "go_to"]
    assert twin_moves, "the guard's go_to must reach the drone"
    assert all(c["result"] == 0 for c in twin_moves)
    assert any(c.get("source") == "twin" for c in book.commands if c["type"] == "go_to")
    assert act["first_duration_s"] >= 1.5
    np.testing.assert_allclose(pos[-1][:2], [0.0, 0.0], atol=0.06)  # still came home
    assert pos[-1][2] < 0.1  # and landed
