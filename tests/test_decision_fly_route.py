"""The return-arrow flight script: a GO flight plan from ``decide`` is uploaded and flown on the
virtual Crazyflie through the cflib API; a NO-GO plan is refused."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.decide import decide
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.shaping import ShaperDesign
from twin_core.sim.cflib_facade import open_sim_link

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "fly_route", ROOT / "experiments" / "flight_scripts" / "fly_route.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Calm:
    def forecast(self, route, belief, n_samples, rng):
        return SwingForecast(np.full(n_samples, 5.0), np.full(n_samples, route.total_duration + 1),
                             peak_acceleration(route))


def _plan(tmp_path, belief):
    d = decide(belief, (0.0, 0.0, 1.0), (0.8, 0.3, 1.0), Calm(), vehicle_mass=0.047,
               shapers=("zvd",), design=ShaperDesign("closed_loop", 6.0, 0.09), n_samples=2,
               durations=(1.5, 2.0))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(d.flight_plan() if d.go else
                               {"format": "swingtwin.flight_plan/1", "decision": d.summary(),
                                "pieces": []}))
    return d, path


def test_go_plan_is_uploaded_and_flown(tmp_path):
    fr = _script()
    d, path = _plan(tmp_path, PayloadBelief(0.0065, 0.0003, 0.3, 0.003, 0.17, 0.05))
    assert d.go
    plan = fr.load_plan(path)
    scf, LogConfig, sleep = open_sim_link("sim://cf21bl")
    from twin_core.sim.cflib_facade import MemoryElement, Poly4D

    sim = scf.cf.sim
    truth = []
    sim.listeners.append(lambda s: truth.append((s.t, *s.x[:3])) if s.tick % 10 == 0 else None)
    book = fr.Logbook()
    with scf:
        fr.fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan, book, hover_s=2.0, hold_s=2.0)
    kinds = [c["type"] for c in sim.command_log]
    assert kinds.index("define_trajectory") < kinds.index("arm") < kinds.index("start_trajectory")
    assert all(c["result"] is True for c in sim.command_log if c["type"] == "mem_write")
    start = next(c for c in sim.command_log if c["type"] == "start_trajectory")
    assert start["result"] == 0
    t = np.array([r[0] for r in truth])
    pos = np.array([r[1:] for r in truth])
    t_end = start["t_cf_ms"] / 1000 + d.route.total_duration + 2.0  # just before landing
    at_goal = pos[np.argmin(np.abs(t - t_end))]
    np.testing.assert_allclose(at_goal, [0.8, 0.3, 1.0], atol=0.03)
    assert pos[-1][2] < 0.1  # landed
    assert all(len(rows) > 100 for rows in book.rows.values())  # 100 Hz logs recorded


def test_no_go_plan_is_refused(tmp_path):
    fr = _script()
    d, path = _plan(tmp_path, PayloadBelief(0.012, 0.0003, 0.25, 0.0025, 0.13, 0.03))
    assert not d.go and d.flight_plan() is None
    with pytest.raises(SystemExit, match="NO-GO"):
        fr.load_plan(path)
