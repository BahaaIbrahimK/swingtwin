"""The cflib-compatible facade: a cflib flight script runs unchanged on the simulator.

Checks the API contract that matters for scripts: log configs validated like cflib (TOC names,
26-byte packets), callbacks with the Crazyflie timestamp at the configured period and values as
they cross the radio (float32), parameters (string values, read-only controller selection, a
velocity limit that really limits), supervisor status bits, SyncLogger, and the example flight
script flown end to end with its flight stored in the twin's format.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from twin_core.io_flight import load_flight
from twin_core.models.params import load_config
from twin_core.sensors.log_schema import BLOCKS, TIME_COL, raw_columns, to_si
from twin_core.sim.cflib_facade import LogConfig, SimCrazyflie, SyncCrazyflie, SyncLogger
from twin_core.sim.crazyflie import CommandRejected

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "flight_scripts" / "fly_hover_goto_land.py"


def load_script():
    spec = importlib.util.spec_from_file_location("fly_hover_goto_land", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_blocks_are_the_twin_log_schema():
    mod = load_script()
    assert {k: [n for n, _ in v] for k, v in mod.BLOCKS.items()} == \
        {k: [v.name for v in vars_] for k, vars_ in BLOCKS.items()}
    assert {k: [t for _, t in v] for k, v in mod.BLOCKS.items()} == \
        {k: [v.ctype for v in vars_] for k, vars_ in BLOCKS.items()}


def test_log_config_is_validated_like_cflib():
    with SyncCrazyflie("sim://cf21bl") as scf:
        cf = scf.cf
        bad = LogConfig("bad", 10)
        bad.add_variable("acc.nope", "float")
        with pytest.raises(KeyError):
            cf.log.add_config(bad)
        big = LogConfig("big", 10)
        for v in ("acc.x", "acc.y", "acc.z", "gyro.x", "gyro.y", "gyro.z", "pm.vbat"):
            big.add_variable(v, "float")  # 28 bytes > 26
        with pytest.raises(AttributeError):
            cf.log.add_config(big)
        ok = LogConfig("ok", 10)
        ok.add_variable("stateEstimate.z")  # stored type taken from the TOC
        cf.log.add_config(ok)
        assert ok.valid and ok.variables[0].fetch_as == "float"


def test_log_callbacks_carry_the_crazyflie_clock_and_radio_types():
    with SyncCrazyflie("sim://cf21bl") as scf:
        cf = scf.cf
        got = []
        lc = LogConfig("mix", 20)
        lc.add_variable("acc.z", "float")
        lc.add_variable("motor.m1_rpm", "uint16_t")
        lc.add_variable("stateEstimate.z", "FP16")
        cf.log.add_config(lc)
        lc.data_received_cb.add_callback(lambda ts, data, conf: got.append((ts, data, conf)))
        cf.sleep(0.2)
        lc.start()
        cf.sleep(0.5)
        lc.stop()
        cf.sleep(0.2)
    ts = np.array([g[0] for g in got])
    assert len(got) == 25 and np.all(np.diff(ts) == 20) and ts[0] == 220
    ts0, data, conf = got[0]
    assert conf is lc
    assert isinstance(data["motor.m1_rpm"], int)
    assert data["acc.z"] == pytest.approx(1.0, abs=1e-6)
    assert np.float32(data["acc.z"]) == data["acc.z"]  # float32 on the wire
    assert data["stateEstimate.z"] == pytest.approx(0.025, abs=2e-4)  # FP16 resolution


def test_params_round_trip_and_velocity_limit_is_effective():
    cf = SimCrazyflie()
    cf.open_link("sim://cf21bl")
    assert cf.param.get_value("posCtlPid.xVelMax") == "1.0"
    cf.param.set_value("posCtlPid.xVelMax", 0.3)
    assert float(cf.param.get_value("posCtlPid.xVelMax")) == pytest.approx(0.3)
    cf.param.set_value("stabilizer.controller", 1)  # PID: accepted
    with pytest.raises(CommandRejected):
        cf.param.set_value("stabilizer.controller", 2)  # Mellinger is not replicated
    with pytest.raises(KeyError):
        cf.param.set_value("nope.nothing", 1)
    # the limit acts in flight: a 2 m go_to in 1 s is capped near 0.3 * 1.1 m/s
    cf.sim.reset_hover((0.0, 0.0, 1.0))
    cf.sim.set_param("posCtlPid.xVelMax", 0.3)
    cf.high_level_commander.go_to(2.0, 0.0, 1.0, 0.0, 1.0)
    vmax = 0.0
    for _ in range(40):
        cf.sleep(0.1)
        vmax = max(vmax, cf.sim.x[3])
    assert 0.25 < vmax < 0.40


def test_supervisor_status_bits_follow_the_flight():
    cf = SimCrazyflie()
    cf.open_link("sim://cf21bl")
    cf.sleep(0.2)
    sup = cf.supervisor
    assert sup.can_be_armed and not sup.is_armed and not sup.can_fly
    sup.send_arming_request(True)
    cf.sleep(0.5)
    assert sup.is_armed and sup.can_fly and not sup.is_flying
    cf.high_level_commander.takeoff(0.5, 1.5)
    cf.sleep(1.0)
    assert sup.is_flying and sup.hl_control_active and not sup.hl_traj_finished
    sup.send_emergency_stop()
    cf.sleep(0.2)
    assert sup.is_locked and not sup.is_armed


def test_sync_logger_advances_the_simulation():
    with SyncCrazyflie("sim://cf21bl") as scf:
        lc = LogConfig("kin", 10)
        lc.add_variable("stateEstimate.z", "float")
        with SyncLogger(scf, lc) as logger:
            samples = [next(logger) for _ in range(5)]
    assert [s[0] for s in samples] == [10, 20, 30, 40, 50]


def test_example_flight_script_flies_and_stores_a_twin_flight(tmp_path):
    mod = load_script()
    scf, LogConfigCls, sleep = mod.connect("sim://cf21bl")
    book = mod.Logbook()
    with scf:
        mod.fly(scf, LogConfigCls, sleep, book, height=0.8, goal=(0.4, -0.2), hover_s=6.0)
        sim = scf.cf.sim
        final = sim.x[:3].copy()
        phase = sim.phase()
    assert [c["type"] for c in book.commands] == ["arm", "takeoff", "go_to", "land", "stop"]
    np.testing.assert_allclose(final[:2], [0.4, -0.2], atol=0.05)
    assert final[2] == pytest.approx(0.025, abs=2e-3) and phase in ("MOTORS IDLE", "LANDED")
    out = mod.save(book, tmp_path / "script_flight", "sim://cf21bl")
    logs, meta = load_flight(out)
    for name in BLOCKS:
        assert list(logs[name].columns) == raw_columns(name)
        assert np.all(np.diff(logs[name][TIME_COL]) == 10)
    kin = to_si("kin", logs["kin"])
    assert kin.z.max() == pytest.approx(0.8, abs=0.12)
    goto = next(c for c in meta["commands"] if c["type"] == "go_to")
    assert goto["x"] == 0.4 and goto["t_cf_ms"] > 3000
