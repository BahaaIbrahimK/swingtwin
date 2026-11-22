"""Supervisor replica (supervisor.c, supervisor_state_machine.c): arming, RPM check, flying /
landed detection, timeouts, emergency stop, tumble. Driven tick by tick like the stabilizer loop
(the supervisor itself only acts every 40 ms)."""

import pytest

from twin_core.firmware.controller_pid import STAB_ABS, STAB_DISABLE, STAB_VELOCITY, Setpoint
from twin_core.firmware.supervisor import (
    ALL,
    ANY,
    CB_ARMED,
    CB_IS_FLYING,
    CB_IS_TUMBLED,
    Supervisor,
    SupervisorState as S,
    conditions_met,
)

LEVEL = (0.0, 0.0, 1.0)  # acc in g, level and at rest
IDLE_RPM = [2950] * 4
IDLE, HOVER = [7000] * 4, [40000] * 4


class Bench:
    """Feeds the supervisor tick by tick (1 ms)."""

    def __init__(self):
        self.sup = Supervisor()
        self.tick = 0
        self.acc, self.ratios, self.rpms, self.sp_ts = LEVEL, [0] * 4, [0] * 4, 0
        self.setpoints_arrive = True  # the HL commander stamps a new setpoint every 10 ms

    def run(self, ms):
        for _ in range(ms):
            self.tick += 1
            if self.setpoints_arrive and self.tick % 10 == 0:
                self.sp_ts = self.tick
            self.sup.update(self.tick, self.acc, self.sp_ts, self.ratios, self.rpms)
        return self.sup.state


def armed_bench():
    b = Bench()
    b.run(100)
    assert b.sup.request_arming(True)
    b.ratios, b.rpms = IDLE, IDLE_RPM
    b.run(400)
    assert b.sup.state == S.READY_TO_FLY
    return b


def test_combiner_semantics():
    assert conditions_met(CB_ARMED, CB_ARMED, 0, ALL)
    assert not conditions_met(CB_ARMED | CB_IS_TUMBLED, CB_ARMED, CB_IS_TUMBLED, ALL)
    assert conditions_met(0, CB_IS_FLYING, CB_ARMED, ANY)  # "not armed" alone triggers ANY
    assert not conditions_met(CB_ARMED, CB_IS_FLYING, CB_ARMED, ANY)


def test_boots_into_preflight_checks_passed_and_arms_only_from_there():
    b = Bench()
    assert not b.sup.request_arming(True)  # not initialised yet
    assert b.run(80) == S.PRE_FLIGHT_CHECKS_PASSED  # two 25 Hz updates
    assert not b.sup.motors_allowed_to_run() and not b.sup.can_fly()
    assert b.sup.request_arming(True) and b.sup.is_armed()
    assert b.run(40) == S.ARMING
    assert b.sup.motors_allowed_to_run() and not b.sup.can_fly()


def test_rpm_check_passes_after_200_ms_in_range():
    b = Bench()
    b.run(80)
    b.sup.request_arming(True)
    b.run(40)
    b.ratios, b.rpms = IDLE, IDLE_RPM
    b.run(160)
    assert b.sup.state == S.ARMING  # in range, but not yet for 200 ms
    b.run(80)
    assert b.sup.state == S.READY_TO_FLY and b.sup.can_fly()


@pytest.mark.parametrize("rpm", [0, 900, 3600])
def test_spinup_timeout_disarms_when_rpm_out_of_range(rpm):
    b = Bench()
    b.run(80)
    b.sup.request_arming(True)
    b.rpms = [rpm] * 4
    b.run(2040)
    assert b.sup.state == S.ARMING
    b.run(80)
    assert b.sup.state in (S.PRE_FLIGHT_CHECKS_NOT_PASSED, S.PRE_FLIGHT_CHECKS_PASSED)
    assert not b.sup.is_armed()


def test_preflight_timeout_disarms_an_idle_armed_drone():
    b = armed_bench()
    b.run(29500)
    assert b.sup.state == S.READY_TO_FLY
    b.run(1000)
    assert b.sup.state != S.READY_TO_FLY and not b.sup.is_armed()


def test_flying_landed_and_auto_disarm_timeline():
    """Motors above idle -> Flying. Back at idle: Landed 2 s later (is-flying hysteresis), then
    disarmed 3 s after that (landing timeout); a new take-off before then returns to Flying."""
    b = armed_bench()
    b.ratios = HOVER
    assert b.run(40) == S.FLYING
    b.run(5000)
    b.ratios = IDLE  # land finished: planner idle -> idle thrust
    b.run(1960)
    assert b.sup.state == S.FLYING
    assert b.run(80) == S.LANDED and b.sup.is_armed() and b.sup.motors_allowed_to_run()
    b.ratios = HOVER
    assert b.run(40) == S.FLYING  # take off again from Landed
    b.ratios = IDLE
    b.run(2100)
    assert b.sup.state == S.LANDED
    b.run(2900)
    assert b.sup.state == S.LANDED
    b.run(200)
    assert not b.sup.is_armed() and not b.sup.motors_allowed_to_run()
    assert b.sup.state in (S.RESET, S.PRE_FLIGHT_CHECKS_NOT_PASSED, S.PRE_FLIGHT_CHECKS_PASSED)


def test_disarm_in_flight_stops_the_motors():
    b = armed_bench()
    b.ratios = HOVER
    b.run(40)
    b.sup.request_arming(False)
    b.run(40)
    assert b.sup.state == S.RESET and not b.sup.motors_allowed_to_run()


def test_emergency_stop_locks_until_reboot():
    b = armed_bench()
    b.ratios = HOVER
    b.run(40)
    b.sup.request_emergency_stop()
    assert b.run(40) == S.EXCEPT_FREE_FALL
    assert not b.sup.motors_allowed_to_run()
    assert b.run(40) == S.LOCKED
    b.run(5000)
    assert b.sup.state == S.LOCKED and not b.sup.request_arming(True)
    assert b.sup.info_bitfield & 0x0040  # "is locked"


def test_tumble_in_flight_crashes_and_recovery_needs_level():
    b = armed_bench()
    b.ratios = HOVER
    b.run(40)
    b.acc = (0.0, 0.87, 0.3)  # tilted ~70 deg for more than 1 s
    b.run(1080)
    assert b.sup.state == S.CRASHED and not b.sup.motors_allowed_to_run()
    assert not b.sup.request_crash_recovery(True)  # still tumbled
    b.acc = LEVEL
    b.run(40)
    assert b.sup.request_crash_recovery(True)
    b.run(80)
    assert b.sup.state in (S.PRE_FLIGHT_CHECKS_NOT_PASSED, S.PRE_FLIGHT_CHECKS_PASSED)


def test_free_fall_is_not_a_tumble():
    b = armed_bench()
    b.ratios = HOVER
    b.run(40)
    b.acc = (0.0, 0.0, 0.0)
    b.run(3000)
    assert b.sup.state == S.FLYING


def test_setpoint_override():
    sup = Supervisor()
    sp = Setpoint((0.0, 0.0, 1.0), 10.0)
    assert all(m == STAB_DISABLE for m in sup.override_setpoint(sp).mode)  # not flying: null
    sup.state = S.FLYING
    assert sup.override_setpoint(sp) is sp
    sup.state = S.WARNING_LEVEL_OUT
    lv = sup.override_setpoint(sp)
    assert (lv.mode.x, lv.mode.y, lv.mode.z) == (STAB_DISABLE, STAB_DISABLE, STAB_ABS)
    assert (lv.mode.roll, lv.mode.pitch, lv.mode.yaw) == (STAB_ABS, STAB_ABS, STAB_VELOCITY)
    assert lv.roll_deg == 0 and lv.pitch_deg == 0 and lv.attitude_rate[2] == 0


def test_commander_watchdog_levels_out_then_cuts_the_motors():
    """No new setpoint for > 0.5 s while flying: level out; > 2 s: free fall, then locked."""
    b = armed_bench()
    b.ratios = HOVER
    b.run(40)
    b.setpoints_arrive = False
    b.run(560)
    assert b.sup.state == S.WARNING_LEVEL_OUT and b.sup.motors_allowed_to_run()
    b.run(1500)
    assert b.sup.state in (S.EXCEPT_FREE_FALL, S.LOCKED) and not b.sup.motors_allowed_to_run()
