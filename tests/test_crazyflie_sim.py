"""Complete flights of the virtual Crazyflie (firmware stack + hybrid physics), from the floor.

A mission (boot, arm, take off, hover, go_to, land, wait) is flown once and checked against
what the firmware and the physics require: commands rejected before arming, the arming RPM
check, the targets reached, the bead lifted and set down first, the landed and disarm timeline,
the motors stopped at the end, and the recorded logs in the real format. Separate flights check
the emergency stop, stop() versus hold, payload changes, and that once airborne the new simulator
reproduces the Step 2 ``FlightSimulator`` (same models, same firmware replica).
"""

from pathlib import Path

import numpy as np
import pytest

from twin_core.firmware.hl_commander import EBUSY
from twin_core.firmware.supervisor import SupervisorState as SS
from twin_core.io_flight import load_flight
from twin_core.models.dynamics import P, V
from twin_core.models.params import PayloadParams, load_config
from twin_core.models.trajectory import RestToRest
from twin_core.sensors.log_schema import BLOCKS, TIME_COL, raw_columns
from twin_core.sim.crazyflie import CommandRejected, CrazyflieSim
from twin_core.sim.recorder import FlightRecorder
from twin_core.sim.simulator import FlightSimulator

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


class Trace:
    """Samples the sim every 10 ms."""

    def __init__(self, sim):
        self.rows = []
        sim.listeners.append(self)

    def __call__(self, sim):
        if sim.tick % 10 == 0:
            pp = sim.payload_position()
            self.rows.append({
                "t": sim.t, "x": sim.x[0], "y": sim.x[1], "z": sim.x[2],
                "bead_z": pp[2] if pp is not None else np.nan,
                "legN": sim.aux.leg_normal, "beadN": sim.aux.bead_normal,
                "taut": sim.dyn.mode == "taut", "phase": sim.phase(),
                "rpm": list(sim.rpms), "ratio": list(sim.stab.motor_ratios),
                "sup": sim.supervisor_state})

    def at(self, t):
        return min(self.rows, key=lambda r: abs(r["t"] - t))

    def between(self, t0, t1):
        return [r for r in self.rows if t0 <= r["t"] < t1]


@pytest.fixture(scope="module")
def mission(cfg):
    sim = CrazyflieSim(cfg)
    trace = Trace(sim)
    rec = FlightRecorder(sim)
    ev = {}
    sim.run(0.3)
    ev["takeoff_before_arming"] = sim.takeoff(1.0, 2.5)
    ev["rpm_before_arming"] = list(sim.rpms)
    ev["arm"] = sim.arm(True)
    sim.run(0.5)
    ev["state_after_arming"] = sim.supervisor_state
    ev["idle_rpm"] = list(sim.rpms)
    ev["t_takeoff"] = sim.t
    ev["takeoff"] = sim.takeoff(1.0, 2.5)
    sim.run(9.0)
    ev["hover_pos"] = sim.x[P].copy()
    ev["t_goto"] = sim.t
    ev["goto"] = sim.go_to(0.5, 0.0, 1.0, 0.0, 2.0)
    sim.run(6.0)
    ev["goto_pos"] = sim.x[P].copy()
    ev["t_land"] = sim.t
    ev["land"] = sim.land(0.0, 3.0)
    sim.run(10.0)
    rec.stop()
    return sim, trace, rec, ev


def test_commands_need_arming_and_arming_spins_motors_to_idle(mission):
    sim, trace, _, ev = mission
    assert ev["takeoff_before_arming"] == EBUSY
    assert ev["rpm_before_arming"] == [0, 0, 0, 0]
    assert ev["arm"] is True
    assert ev["state_after_arming"] == SS.READY_TO_FLY
    assert all(1000 <= r <= 3500 for r in ev["idle_rpm"])  # the firmware's arming window
    phases = [r["phase"] for r in trace.rows]
    assert phases[0] == "DISARMED" and "ARMING" in phases and "ARMED" in phases


def test_takeoff_and_go_to_reach_their_targets(mission):
    """Firmware behaviour, not a model error: thrustBase (30000, ~37 g) is below the hover thrust,
    so the drone lags the take-off trajectory, the z-position integrator (ki 0.5) winds up and
    the drone overshoots by ~10 cm, then creeps back with a ~3.4 s time constant."""
    _, trace, _, ev = mission
    assert ev["takeoff"] == 0 and ev["goto"] == 0
    hover = trace.between(ev["t_takeoff"], ev["t_goto"])
    z = np.array([r["z"] for r in hover])
    assert 1.03 < z.max() < 1.12  # the overshoot
    i_peak = int(np.argmax(z))
    assert np.all(np.diff(z[i_peak:]) < 1e-3)  # then a monotone creep back down
    np.testing.assert_allclose(ev["hover_pos"][:2], [0.0, 0.0], atol=0.01)
    assert 1.0 < ev["hover_pos"][2] < 1.07
    np.testing.assert_allclose(ev["goto_pos"], [0.5, 0.0, 1.0], atol=0.03)


def test_bead_is_lifted_by_the_string_and_carried(mission):
    _, trace, _, ev = mission
    t0 = ev["t_takeoff"]
    lifted = [r for r in trace.between(t0, ev["t_land"]) if r["bead_z"] > 0.01]
    assert lifted, "the bead never left the floor"
    first = lifted[0]
    # the string pulls the bead off the floor once the hook is L + r above it
    assert first["z"] == pytest.approx(0.015 + 0.25 + 0.0075, abs=0.03)
    hover = trace.between(t0 + 5.0, ev["t_land"])
    assert all(r["taut"] and r["bead_z"] > 0.6 for r in hover)


def test_landing_sets_the_bead_down_first_then_stops_motors_and_disarms(mission):
    sim, trace, _, ev = mission
    after = trace.between(ev["t_land"], 1e9)
    t_bead = next(r["t"] for r in after if r["beadN"] > 0)
    t_legs = next(r["t"] for r in after if r["legN"] > 0)
    assert t_bead < t_legs - 0.2
    phases = [r["phase"] for r in after]
    i = phases.index("LANDING")
    assert phases.index("LANDED") > i and phases[-1] == "DISARMED"
    # firmware timeline: land trajectory ends -> idle thrust; Landed 2 s later; disarmed +3 s
    t_end = ev["t_land"] + 3.0
    landed = next(r["t"] for r in after if r["phase"] == "LANDED")
    disarmed = next(r["t"] for r in after if r["t"] > landed and r["phase"] == "DISARMED")
    assert landed - t_end == pytest.approx(2.0, abs=0.1)
    assert disarmed - landed == pytest.approx(3.0, abs=0.1)
    last = trace.rows[-1]
    assert last["rpm"] == [0, 0, 0, 0] and last["ratio"] == [0, 0, 0, 0]
    assert last["z"] == pytest.approx(0.025, abs=1e-3) and not last["taut"]
    np.testing.assert_allclose([last["x"], last["y"]], [0.5, 0.0], atol=0.05)


def test_recorded_logs_have_the_real_format(mission, tmp_path):
    sim, _, rec, ev = mission
    logs = rec.logs()
    for name in BLOCKS:
        df = logs[name]
        assert list(df.columns) == raw_columns(name)
        assert np.all(np.diff(df[TIME_COL]) == 10)
    assert logs["imu"]["acc.z"].iloc[0] == pytest.approx(1.0, abs=1e-6)  # on the floor: 1 g
    d = rec.save(tmp_path / "flight", str(CONFIG))
    logs2, meta, truth = load_flight(d, with_truth=True)
    assert {c["type"] for c in meta["commands"]} >= {"arm", "takeoff", "go_to", "land"}
    goto = next(c for c in meta["commands"] if c["type"] == "go_to")
    assert goto["t_cf_ms"] == round(ev["t_goto"] * 1000) and goto["x"] == 0.5
    assert len(truth) == len(rec.truth_rows) and truth.cable_taut.any()
    for name in BLOCKS:
        assert logs2[name].equals(logs[name])


def test_emergency_stop_drops_the_drone_and_locks(cfg):
    sim = CrazyflieSim(cfg)
    sim.run(0.2)
    sim.arm()
    sim.run(0.5)
    sim.takeoff(1.0, 2.0)
    sim.run(5.0)
    assert sim.x[2] > 0.8
    sim.emergency_stop()
    sim.run(0.05)
    assert sim.out.ratio == [0, 0, 0, 0] and not sim.out.motors_running
    sim.run(2.0)
    assert sim.phase() == "LOCKED" and sim.supervisor_state == SS.LOCKED
    assert sim.x[2] == pytest.approx(0.025, abs=3e-3)  # fell to the floor
    assert sim.rpms == [0, 0, 0, 0]
    assert not sim.arm(True)  # a reboot (reset) is required


def test_stop_cuts_motors_but_hold_hovers_in_place(cfg):
    """HL stop() = null setpoint = idle thrust: the drone falls. hold() = go_to(current
    position): the drone brakes and stays."""
    sim = CrazyflieSim(cfg)
    sim.reset_hover((0.0, 0.0, 1.0))
    sim.go_to(1.0, 0.0, 1.0, 0.0, 2.0)
    sim.run(1.0)  # mid-move, at speed
    x_hold = sim.x[P].copy()
    sim.hold(1.0)
    sim.run(5.0)
    assert np.linalg.norm(sim.x[V]) < 0.02
    assert abs(sim.x[0] - x_hold[0]) < 0.15 and abs(sim.x[2] - 1.0) < 0.05
    z0 = sim.x[2]
    sim.stop()
    sim.run(0.3)
    assert sim.stab.motor_ratios == [7000] * 4  # idle thrust while still armed
    assert sim.x[2] < z0 - 0.3  # falling


def test_payload_changes_only_on_the_ground_disarmed(cfg):
    sim = CrazyflieSim(cfg)
    sim.run(0.2)
    sim.set_payload(None)
    assert sim.config.payload is None and sim.payload_position() is None
    heavy = PayloadParams(mass=0.008, cable_length=0.30, radius=0.006)
    sim.set_payload(heavy)
    assert sim.payload_position()[2] == pytest.approx(0.006, abs=1e-3)
    sim.arm()
    sim.run(0.5)
    with pytest.raises(CommandRejected):
        sim.set_payload(None)  # armed
    sim.takeoff(0.8, 2.0)
    sim.run(6.0)
    assert sim.dyn.mode == "taut"
    assert sim.x[2] - sim.payload_position()[2] == pytest.approx(0.015 + 0.30, abs=0.02)


def test_flying_without_payload(cfg):
    sim = CrazyflieSim(cfg.with_payload(None))
    sim.run(0.2)
    sim.arm()
    sim.run(0.5)
    sim.takeoff(0.7, 2.0)
    sim.run(18.0)  # 16 s after the take-off trajectory: the integrator wind-up has decayed
    assert sim.x[2] == pytest.approx(0.7, abs=0.01)
    assert sim.dyn.mode == "none" and sim.aux.leg_normal == 0.0


def test_airborne_flight_matches_the_step2_flight_simulator(cfg):
    """Started in the same hover, the same go_to flown through the HL commander replica and
    through FlightSimulator's reference function gives the same flight (the planner polynomial
    and the 7th-order smoothstep differ only by round-off)."""
    start, goal, T = (0.0, 0.0, 1.0), (0.4, -0.2, 1.1), 1.5
    sim = CrazyflieSim(cfg)
    sim.reset_hover(start)
    rec = FlightRecorder(sim)
    sim.run(0.5)
    t0 = sim.t
    sim.go_to(*goal, 0.0, T)
    sim.run(3.5)
    rec.stop()

    ref = FlightSimulator(cfg)
    ref.reset(position=start)
    res = ref.run(RestToRest(start, goal, T, t0=t0), 4.0)

    a, b = rec.truth(), res.truth
    assert len(a) == len(b)
    for col in ("x", "y", "z", "vx", "vz", "theta_x", "theta_y", "tension", "omega_1"):
        np.testing.assert_allclose(a[col].to_numpy(), b[col].to_numpy(), rtol=1e-9, atol=1e-9)
    for name in BLOCKS:
        np.testing.assert_allclose(rec.logs()[name].to_numpy(dtype=float),
                                   res.logs[name].to_numpy(dtype=float), rtol=1e-9, atol=1e-6)
    assert a.x.iloc[-1] == pytest.approx(0.4, abs=0.02)
