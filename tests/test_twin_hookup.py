"""Part C: the twin hooked into SwingSim. Automatic analysis windows on free flights, the
calibration hover, and the identification of a recorded session against the hidden truth."""

import time
from pathlib import Path

import numpy as np
import pytest

from swingsim.session import CommandError, SimSession
from swingsim.twin import attach
from twin_core.identification.windows import NoHoverWindow, detect_windows
from twin_core.io_flight import load_flight
from twin_core.models.params import load_config
from twin_core.sensors.log_schema import to_si
from twin_core.sim.crazyflie import CrazyflieSim
from twin_core.sim.recorder import FlightRecorder

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


def fly(sim, hover_s=12.0, moves=((0.25, 0.0, 1.0, 1.2),), after_s=8.0):
    """Arm, take off to 1 m, hover, the given go_to moves, land; recorded from the floor."""
    rec = FlightRecorder(sim)
    sim.run(0.3)
    sim.arm()
    sim.run(0.6)
    sim.takeoff(1.0, 2.5)
    sim.run(2.5 + hover_s)
    for x, y, z, T in moves:
        sim.go_to(x, y, z, 0.0, T)
        sim.run(T + after_s)
    sim.land(0.0, 4.0)
    sim.run(6.0)
    rec.stop()
    return rec


@pytest.fixture(scope="module")
def flight():
    sim = CrazyflieSim(load_config(CONFIG))
    return fly(sim)


# ---------------------------------------------------------------- window detection
def test_hover_window_follows_the_settling_rule_and_avoids_moves(flight):
    cmds = flight.commands()
    w = detect_windows(flight.logs()["kin"], cmds)
    to = next(c for c in cmds if c["type"] == "takeoff")
    goto = next(c for c in cmds if c["type"] == "go_to")
    land = next(c for c in cmds if c["type"] == "land")
    t_to_end = to["t_cf_ms"] / 1000 + to["duration_s"]
    assert w.hover[0] >= t_to_end + 6.0  # >= 6 s after the take-off plan ends
    assert w.hover[1] - w.hover[0] >= 4.0
    assert w.hover[1] <= goto["t_cf_ms"] / 1000  # before the commanded nudge
    assert w.analysis == (w.hover[0], land["t_cf_ms"] / 1000)  # up to the landing command
    tr = flight.truth()
    sel = (tr.index >= w.hover[0]) & (tr.index <= w.hover[1])
    speed = np.linalg.norm(tr.loc[sel, ["vx", "vy", "vz"]].to_numpy(), axis=1)
    assert speed.max() < 0.05  # really a steady hover (noise-free flight)
    pw = w.as_protocol_windows()
    assert pw["mass"] == [list(w.hover)] and pw["free_swing"][0][1] == w.analysis[1]


def test_window_detection_works_with_sensor_noise():
    from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE
    from twin_core.sim.simulator import SimOptions

    sim = CrazyflieSim(load_config(CONFIG), SimOptions(noise=ASSUMED_INFLIGHT_NOISE, seed=3))
    rec = fly(sim, moves=())
    w = detect_windows(rec.logs()["kin"], rec.commands())
    assert w.hover[1] - w.hover[0] >= 4.0


def test_short_or_restless_flights_have_no_hover_window(flight):
    cmds = flight.commands()
    to = next(c for c in cmds if c["type"] == "takeoff")
    short = [c for c in cmds if c["type"] != "land"] + [
        {"t_cf_ms": to["t_cf_ms"] + 9000, "type": "land", "result": 0, "duration_s": 3.0}]
    with pytest.raises(NoHoverWindow, match="needs"):
        detect_windows(flight.logs()["kin"], short)
    with pytest.raises(NoHoverWindow, match="no accepted take-off"):
        detect_windows(flight.logs()["kin"], [c for c in cmds if c["type"] != "takeoff"])
    restless = cmds + [{"t_cf_ms": to["t_cf_ms"] + 2500 + 6000 + 1000 * k, "type": "go_to",
                        "result": 0, "duration_s": 1.0} for k in range(20)]
    with pytest.raises(NoHoverWindow, match="no 4 s stretch"):
        detect_windows(flight.logs()["kin"], restless)


# ---------------------------------------------------------------- the twin inside SwingSim
def test_calibration_then_identification_of_a_recorded_session(tmp_path):
    """The Part C path end to end, on a session without the real-time runner (the simulator
    is stepped directly): calibration hover, a recorded payload flight with sensor noise and two
    nudges, then the twin's estimate against the hidden truth (proposal budget: mass +/- 1 g,
    length +/- 10 %)."""
    session = SimSession(CONFIG, tmp_path / "flights", noise="assumed_inflight")
    twin = attach(session)
    with pytest.raises(CommandError, match="calibration"):
        session.handle({"cmd": "identify"})
    session.handle({"cmd": "calibration_hover"})
    while twin.busy:  # the mission thread steps the simulator itself (no runner running)
        time.sleep(0.05)
    assert twin.calibration is not None, twin.status
    assert twin.calibration["kappa"] == pytest.approx(1.0, abs=0.01)
    assert session.sim.config.payload is not None  # the bead was put back
    assert (tmp_path / "flights" / "calibration.json").exists()

    sim = session.sim
    session.handle({"cmd": "record_start"})
    sim.run(0.3)
    session.handle({"cmd": "arm"})
    sim.run(0.6)
    session.handle({"cmd": "takeoff", "height": 1.0, "duration": 2.5})
    sim.run(2.5 + 16.0)
    session.handle({"cmd": "go_to", "x": 0.25, "y": 0.0, "z": 1.0, "duration": 1.2})
    sim.run(7.2)
    session.handle({"cmd": "go_to", "x": 0.0, "y": 0.0, "z": 1.0, "duration": 1.2})
    sim.run(7.2)
    session.handle({"cmd": "land"})
    sim.run(9.0)
    path = session.handle({"cmd": "record_stop"})["path"]
    _, meta = load_flight(path)
    assert "mass" in meta["protocol"]["windows"]  # detected and stored at save time

    r = twin.identify(block=True)
    assert r is not None, twin.status
    assert r["mass_g"] == pytest.approx(r["true_mass_g"], abs=1.0)
    assert abs(r["mass_g"] - r["true_mass_g"]) < 3 * r["mass_std_g"] + 0.3
    assert r["length_m"] == pytest.approx(r["true_length_m"], rel=0.10)
    lo, hi = r["length_95_m"]
    assert lo < r["length_m"] < hi
    assert (Path(path) / "identification.json").exists()
    tel = session.telemetry()["twin"]
    assert tel["result"]["mass_g"] == pytest.approx(r["mass_g"]) and not tel["busy"]
    # M4: the identification hands its full swing-filter parameters to the live twin (used from
    # the next flight on, and kept on disk for a restart); the calibration hover's commands are
    # tagged as the autopilot's
    lp = r["live_params"]
    assert lp["length"] == pytest.approx(r["length_m"]) and len(lp["biases"]) == 2
    assert lp["mass_ratio"] == pytest.approx(r["mass_g"] / 1e3 / twin.calibration["vehicle_mass"])
    assert session.live.est.params.length == pytest.approx(lp["length"])
    assert session.telemetry()["twin_live"]["params"]["length_m"] == pytest.approx(lp["length"], abs=1e-4)
    assert (tmp_path / "flights" / "live_params.json").exists()
    _, cal_meta = load_flight(twin.calibration["flight"])
    assert {c.get("source") for c in cal_meta["commands"]} == {"autopilot"}
    _, meta = load_flight(path)
    assert {c.get("source") for c in meta["commands"]} == {"user"}
    twin.close()
