"""Bead turbulence (SimOptions.payload_turbulence_q), added after lab session 2: the real bead is
forced by the rotor wake (identified process noise ~0.3-0.5 rad^2/s^3 against ~0.005 in the
simulator without it). Off by default, so every earlier result is unchanged."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.forecast import SimulationForecaster
from twin_core.decision.api import PayloadBelief
from twin_core.decision.metrics import total_swing_deg
from twin_core.decision.routes import RouteSpec
from twin_core.models.params import load_config
from twin_core.protocol import FlightProtocol, HoldFor
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.simulator import FlightSimulator, SimOptions
from twin_core.virtual_lab import run_protocol

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")
HOVER = FlightProtocol("hover", [0.0, 0.0, 1.0], [HoldFor(6.0, "hover")])


def _hover_swing_rms(q, seed=3, config=CONFIG):
    res = run_protocol(config, HOVER, SimOptions(seed=seed, payload_turbulence_q=q))
    sel = res.truth.index >= 2.0
    return float(np.sqrt(np.mean(total_swing_deg(res.truth)[sel] ** 2))), res


def test_zero_turbulence_is_the_old_model_exactly():
    a = run_protocol(CONFIG, HOVER, SimOptions(seed=5))
    b = run_protocol(CONFIG, HOVER, SimOptions(seed=5, payload_turbulence_q=0.0))
    assert a.truth.equals(b.truth)
    assert all(a.logs[k].equals(b.logs[k]) for k in a.logs)


def test_turbulence_makes_the_bead_swing_in_hover_and_grows_with_q():
    quiet, _ = _hover_swing_rms(0.0)
    mild, _ = _hover_swing_rms(0.1)
    strong, res = _hover_swing_rms(0.4)
    assert quiet < 0.05  # noise-free hover without forcing: the bead hangs still
    assert 1.0 < mild < strong
    assert res.min_tension > 0  # the cable stays taut


def test_turbulence_is_reproducible_and_needs_a_payload():
    _, a = _hover_swing_rms(0.3, seed=9)
    _, b = _hover_swing_rms(0.3, seed=9)
    assert a.truth.equals(b.truth)
    bare = run_protocol(CONFIG.with_payload(None), HOVER, SimOptions(payload_turbulence_q=0.3))
    assert np.isfinite(bare.truth.z).all()
    with pytest.raises(ValueError):
        FlightSimulator(CONFIG, SimOptions(payload_turbulence_q=-0.1)).reset()


def test_forecaster_applies_turbulence_to_the_noisy_runs_only():
    route = RouteSpec((0, 0, 1), (0.3, 0, 1), 1.5)
    belief = PayloadBelief(0.009, 0.0005, 0.17, 0.004, 0.9, 0.1)
    fc = SimulationForecaster(CONFIG, NOISE_PRESETS["measured_c1"], workers=0,
                              delivery_samples=2, payload_turbulence_q=0.25)
    plan = fc._plan(route, belief, 3, np.random.default_rng(0))
    clean, noisy = plan["jobs"][:plan["n_clean"]], plan["jobs"][plan["n_clean"]:]
    assert [j[-1] for j in clean] == [0.0, 0.0] and [j[-1] for j in noisy] == [0.25] * 3
    assert SimulationForecaster(CONFIG).payload_turbulence_q == 0.0


def _crazyflie_hover_swing(q, seed=3, fly_s=12.0):
    """Full-flight simulator (the cflib facade's drone): take off, hover, RMS swing of the last
    6 s; also the swing while still on the floor before arming."""
    from twin_core.decision.metrics import total_swing_deg
    from twin_core.sim.cflib_facade import open_sim_link

    scf, LogConfig, sleep = open_sim_link("sim://cf21bl")
    sim = scf.cf.sim
    sim.opt = SimOptions(payload_turbulence_q=q, seed=seed)
    sim.reset_on_ground()
    rows = []
    sim.listeners.append(lambda s: rows.append(s.truth_row()) if s.tick % 10 == 0 else None)
    with scf:
        sleep(1.0)
        on_floor = len(rows)
        scf.cf.supervisor.send_arming_request(True)
        sleep(1.0)
        scf.cf.high_level_commander.takeoff(1.0, 2.5)
        sleep(fly_s)
    import pandas as pd
    tr = pd.DataFrame(rows)
    late = tr[tr.t >= tr.t.iloc[-1] - 6.0]
    return float(np.sqrt(np.mean(total_swing_deg(late) ** 2))), tr.iloc[:on_floor]


def test_full_flight_simulator_applies_the_wake_only_in_flight():
    quiet, floor_q = _crazyflie_hover_swing(0.0)
    windy, floor_w = _crazyflie_hover_swing(0.5)
    assert quiet < 0.3 and windy > 2.0  # the bead is buffeted in flight
    # on the floor (not flying) there is no forcing: identical bead states with and without q
    assert np.allclose(floor_q[["payload_x", "payload_y"]].to_numpy(),
                       floor_w[["payload_x", "payload_y"]].to_numpy())
