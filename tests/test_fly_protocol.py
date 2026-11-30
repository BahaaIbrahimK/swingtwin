"""The lab flight script (experiments/flight_scripts/fly_protocol.py) rehearsed on sim://.

The script talks to the drone only through the cflib interface, so on sim:// it runs exactly as it
will on the radio. A calibration flight (no payload) and an identification flight (a hidden
6.5 g bead on 0.30 m) are flown, stored, and identified by the twin's own pipeline: the protocol
windows must line up with the Crazyflie clock, the measured values must be stored, the landing must
be slow and soft, and the identified mass and length must match the hidden truth."""

import importlib.util
from pathlib import Path

import pytest

from twin_core.firmware.supervisor import SupervisorState
from twin_core.identification.mass import calibrate_thrust
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.validation import SCALE_STD_KG
from twin_core.io_flight import load_flight
from twin_core.models.params import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
_spec = importlib.util.spec_from_file_location(
    "fly_protocol", REPO / "experiments" / "flight_scripts" / "fly_protocol.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

PROTOCOL_T0 = 0.5 + 1.0 + fp.TAKEOFF_S + fp.SETTLE_S  # controller param, arm, take-off, settle


def test_landing_is_slow_and_protocols_are_the_twin_ones():
    assert fp.land_duration(1.0) == 4.0 and fp.land_duration(0.5) == 3.0
    assert fp.land_duration(2.0) == 8.0
    for name in ("calibration", "identify", "hover"):
        fp.protocol_for(name, 1.0, 20.0).validate()  # acceleration and settling rules
    assert fp.protocol_for("calibration", 1.0, 20.0).windows("mass")
    nudges = fp.protocol_for("identify", 1.0, 20.0).windows("nudge")
    assert [b - a for a, b in nudges] == pytest.approx([fp.NUDGE_S, fp.NUDGE_S])
    assert fp.protocol_for("hover", 1.0, 20.0).windows("hover") == [(6.0, 26.0)]
    with pytest.raises(ValueError):
        fp.protocol_for("dance", 1.0, 20.0)


@pytest.fixture(scope="module")
def flights(tmp_path_factory):
    d = tmp_path_factory.mktemp("lab")
    cal = fp.main(["calibration", "--out", str(d / "cal"), "--seed", "11"])
    ident = fp.main(["identify", "--sim-payload", "6.5,0.30", "--seed", "12",
                     "--out", str(d / "ident"), "--scale-payload-g", "6.52",
                     "--ruler-length-m", "0.300", "--note", "rehearsal"])
    return cal, ident


def test_flights_are_stored_with_protocol_timing_and_measured_values(flights):
    cal, ident = flights
    _, cal_meta = load_flight(cal)
    assert cal_meta["payload"] is None and cal_meta["source"] == "simulation"
    assert [c["type"] for c in cal_meta["commands"]] == \
        ["controller", "origin", "supervisor_check", "arm", "supervisor_check", "takeoff",
         "protocol_start", "land", "stop"]
    logs, meta, truth = load_flight(ident, with_truth=True)
    assert meta["payload"]["mass"] == pytest.approx(0.0065)
    assert meta["payload"]["cable_length"] == pytest.approx(0.30)
    assert meta["measured"] == {"vehicle_g": None, "payload_g": 6.52, "length_m": 0.3}
    assert meta["note"] == "rehearsal" and meta["options"]["noise_preset"] == "assumed_inflight"
    t0 = meta["protocol_t0_cf_s"]
    assert t0 == pytest.approx(PROTOCOL_T0)
    # the nudges were sent at their protocol times on the Crazyflie clock
    sent = [c["t_cf_ms"] / 1000.0 - t0 for c in meta["commands"] if c["type"] == "go_to"]
    planned = [a for a, _ in meta["protocol"]["windows"]["nudge"]]
    assert sent == pytest.approx(planned, abs=0.011)
    # moves are relative to the take-off spot: nudge out by +0.25 m in x, then back to the start
    origin = next(c for c in meta["commands"] if c["type"] == "origin")
    goes = [c for c in meta["commands"] if c["type"] == "go_to"]
    assert goes[0]["x"] - origin["x"] == pytest.approx(0.25)
    assert goes[1]["x"] == pytest.approx(origin["x"]) and goes[0]["y"] == pytest.approx(origin["y"])
    # slow landing (4 s from 1 m), on the legs at the end, never crashed
    land = next(c for c in meta["commands"] if c["type"] == "land")
    assert land["duration_s"] == 4.0
    assert truth.z.iloc[-1] < 0.05
    assert SupervisorState.CRASHED not in set(truth.supervisor_state)
    assert SupervisorState.FLYING in set(truth.supervisor_state)  # the state column is live


def test_the_twin_identifies_the_rehearsal_flight(flights):
    cal, ident = flights
    config = load_config(CONFIG)
    cal_logs, cal_meta = load_flight(cal)
    t0 = cal_meta["protocol_t0_cf_s"]
    (w0, w1), = cal_meta["protocol"]["windows"]["mass"]
    calibration = calibrate_thrust(cal_logs["mot"], (w0 + t0, w1 + t0), config.vehicle,
                                   config.vehicle.mass, SCALE_STD_KG)
    logs, meta = load_flight(ident)
    s = identify_flight(logs, meta, config, calibration).summary()
    assert abs(s["payload_mass_g"] - 6.5) < max(3 * s["payload_mass_std_g"], 0.3)
    lo, hi = s["length_95_m"]
    assert lo <= 0.30 <= hi and hi - lo < 0.03


def test_tilt_watch_lands_on_a_sustained_tilt_only():
    import math
    import pytest
    from fly_hover_goto_land import Logbook
    from fly_protocol import TILT_LAND_DEG, TiltLand, latest_tilt_deg, make_guarded_sleep

    def quat(tilt_deg):  # rotation about x by tilt
        h = math.radians(tilt_deg) / 2
        return [math.sin(h), 0.0, 0.0, math.cos(h)]

    class Sup:
        def send_emergency_stop(self):
            raise AssertionError("a tilt must land, never cut the motors")

    class CF:
        supervisor = Sup()

    book = Logbook()
    book.rows["kin"] = [[0, 0.0, 0.0, 1.5, 0, 0, 0], [10, 0.0, 0.0, 1.5, 0, 0, 0]]
    feed = iter([5.0, TILT_LAND_DEG + 3, 5.0, TILT_LAND_DEG + 3, TILT_LAND_DEG + 4, 5.0])

    def sleep(dt):  # each 50 ms step brings one new attitude row
        book.rows["att"].append([0, *quat(next(feed))])

    g = make_guarded_sleep(CF(), book, sleep, 0.0, 0.0, 1.5)
    assert latest_tilt_deg(Logbook()) is None
    g(0.15)  # 5, 21 (one tilted sample), 5: no landing
    assert latest_tilt_deg(book) == pytest.approx(5.0, abs=1e-6)
    with pytest.raises(TiltLand):
        g(0.15)  # 21, 22: two in a row -> land
    assert any(c["type"] == "tilt_land" for c in book.commands)
    assert issubclass(TiltLand, KeyboardInterrupt)  # handled by the landing path
