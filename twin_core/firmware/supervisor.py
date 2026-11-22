"""Replica of the supervisor (firmware 2026.08, commit 54f31e2): the arming / flying / landed /
locked state machine that decides whether the motors may run.

Sources: ``src/modules/src/supervisor_state_machine.c`` (SM Lnn: the transition tables and how
conditions are combined), ``src/modules/src/supervisor.c`` (SV Lnn: the conditions, the actions on
entering a state, the setpoint override), ``src/modules/src/crtp_supervisor.c`` (arming and
emergency-stop commands), ``src/platform/interface/platform_defaults.h`` and
``src/modules/src/Kconfig`` (thresholds and timeouts). Build configuration: cf21bl defconfig, i.e.
CONFIG_MOTORS_REQUIRE_ARMING=y (no auto-arming) and bidirectional DShot (RPM checks enabled).
Not modelled: deck faults (no deck supervisor), the emergency-stop watchdog (never armed by
cflib unless ``send_emergency_stop_watchdog`` is used), crash detection by G-force (disabled by
default: CONFIG_SUPERVISOR_CRASH_DETECTION_G = 0).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

from .controller_pid import STAB_ABS, STAB_DISABLE, STAB_VELOCITY, Setpoint, SetpointMode
from .planner import TrajectoryState

RATE_SUPERVISOR_HZ = 25  # stabilizer_types.h RATE_SUPERVISOR
RATE_MAIN_LOOP = 1000


class SupervisorState(IntEnum):
    """supervisor_state_machine.h L29-43."""

    NOT_INITIALIZED = 0
    PRE_FLIGHT_CHECKS_NOT_PASSED = 1
    PRE_FLIGHT_CHECKS_PASSED = 2
    ARMING = 3
    READY_TO_FLY = 4
    FLYING = 5
    LANDED = 6
    RESET = 7
    WARNING_LEVEL_OUT = 8
    EXCEPT_FREE_FALL = 9
    LOCKED = 10
    CRASHED = 11


STATE_NAMES = ("Not initialized", "Pre-flight checks not passed", "Pre-flight checks passed",
               "Arming", "Ready to fly", "Flying", "Landed", "Reset", "Warning, level out",
               "Exception, free fall", "Locked", "Crashed")  # SM L39-52

# condition bits, supervisor_state_machine.h L46-79
CB_ARMED = 1 << 0
CB_IS_FLYING = 1 << 1
CB_IS_TUMBLED = 1 << 2
CB_COMMANDER_WDT_WARNING = 1 << 3
CB_COMMANDER_WDT_TIMEOUT = 1 << 4
CB_EMERGENCY_STOP = 1 << 5
CB_CRASHED = 1 << 6
CB_PREFLIGHT_TIMEOUT = 1 << 7
CB_LANDING_TIMEOUT = 1 << 8
CB_DECK_FAULT = 1 << 9
CB_RPM_AT_ARMING_VALID = 1 << 10
CB_SPINUP_TIMEOUT = 1 << 11
CB_MOTORS_NOT_RESPONDING = 1 << 12
CB_NONE = 0

ALL, ANY, ALWAYS, NEVER = 0, 1, 2, 3  # SupervisorConditionCombiner_t


@dataclass(frozen=True)
class Transition:
    new_state: SupervisorState
    triggers: int = CB_NONE
    negated_triggers: int = CB_NONE
    trigger_combiner: int = ALWAYS
    blockers: int = CB_NONE
    negated_blockers: int = CB_NONE
    blocker_combiner: int = NEVER


S = SupervisorState
TRANSITIONS: dict[SupervisorState, tuple[Transition, ...]] = {  # SM L73-371, in table order
    S.NOT_INITIALIZED: (Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED),),
    S.PRE_FLIGHT_CHECKS_NOT_PASSED: (
        Transition(S.EXCEPT_FREE_FALL, CB_EMERGENCY_STOP, CB_NONE, ANY),
        Transition(S.PRE_FLIGHT_CHECKS_PASSED, blockers=CB_IS_TUMBLED | CB_DECK_FAULT,
                   blocker_combiner=ANY),
    ),
    S.PRE_FLIGHT_CHECKS_PASSED: (
        Transition(S.EXCEPT_FREE_FALL, CB_EMERGENCY_STOP, CB_NONE, ANY),
        Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED, CB_IS_TUMBLED | CB_DECK_FAULT, CB_NONE, ANY),
        Transition(S.ARMING, CB_ARMED, CB_NONE, ALL, CB_IS_TUMBLED, CB_NONE, ANY),
    ),
    S.ARMING: (  # transitionsMotorsSpinup
        Transition(S.EXCEPT_FREE_FALL, CB_EMERGENCY_STOP, CB_NONE, ANY),
        Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED, CB_IS_TUMBLED | CB_SPINUP_TIMEOUT, CB_ARMED,
                   ANY),
        Transition(S.READY_TO_FLY, CB_RPM_AT_ARMING_VALID, CB_NONE, ALL),
    ),
    S.READY_TO_FLY: (
        Transition(S.EXCEPT_FREE_FALL, CB_EMERGENCY_STOP | CB_MOTORS_NOT_RESPONDING, CB_NONE, ANY),
        Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED,
                   CB_IS_TUMBLED | CB_PREFLIGHT_TIMEOUT | CB_DECK_FAULT, CB_ARMED, ANY),
        Transition(S.FLYING, CB_IS_FLYING, CB_NONE, ALL),
    ),
    S.FLYING: (
        Transition(S.EXCEPT_FREE_FALL, CB_COMMANDER_WDT_TIMEOUT | CB_EMERGENCY_STOP
                   | CB_DECK_FAULT | CB_MOTORS_NOT_RESPONDING, CB_NONE, ANY),
        Transition(S.CRASHED, CB_IS_TUMBLED, CB_NONE, ANY),
        Transition(S.RESET, CB_NONE, CB_ARMED, ALL),
        Transition(S.WARNING_LEVEL_OUT, CB_COMMANDER_WDT_WARNING, CB_NONE, ALL),
        Transition(S.LANDED, CB_NONE, CB_IS_FLYING, ALL),
    ),
    S.LANDED: (
        Transition(S.RESET, CB_LANDING_TIMEOUT, CB_ARMED, ANY),
        Transition(S.EXCEPT_FREE_FALL, CB_MOTORS_NOT_RESPONDING, CB_NONE, ALL),
        Transition(S.FLYING, CB_IS_FLYING, CB_NONE, ALL),
    ),
    S.RESET: (Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED),),
    S.WARNING_LEVEL_OUT: (
        Transition(S.EXCEPT_FREE_FALL, CB_COMMANDER_WDT_TIMEOUT | CB_IS_TUMBLED
                   | CB_EMERGENCY_STOP | CB_DECK_FAULT, CB_NONE, ANY),
        Transition(S.EXCEPT_FREE_FALL, CB_MOTORS_NOT_RESPONDING, CB_NONE, ALL),
        Transition(S.FLYING, CB_NONE, CB_COMMANDER_WDT_WARNING | CB_COMMANDER_WDT_TIMEOUT, ALL),
    ),
    S.EXCEPT_FREE_FALL: (Transition(S.LOCKED),),
    S.LOCKED: (Transition(S.LOCKED, trigger_combiner=NEVER, blocker_combiner=ALWAYS),),
    S.CRASHED: (  # transitionsTumbled
        Transition(S.PRE_FLIGHT_CHECKS_NOT_PASSED, CB_NONE, CB_CRASHED | CB_IS_TUMBLED, ALL),
        Transition(S.LOCKED, CB_EMERGENCY_STOP, CB_NONE, ALL),
    ),
}


def _all_set(conditions: int, requirements: int) -> bool:
    return (~conditions & requirements) == 0  # SM L383-385


def _any_set(conditions: int, requirements: int) -> bool:
    return (conditions & requirements) != 0  # SM L387-389


def conditions_met(conditions: int, required: int, negated: int, combiner: int) -> bool:
    """areConditionsMet, SM L391-412."""
    if combiner == ALL:
        return _all_set(conditions, required) and not _any_set(conditions, negated)
    if combiner == ANY:
        return _any_set(conditions, required) or not _all_set(conditions, negated)
    return combiner == ALWAYS


def state_update(state: SupervisorState, conditions: int) -> SupervisorState:
    """supervisorStateUpdate / findTransition, SM L414-449: the first matching transition wins."""
    for tr in TRANSITIONS[state]:
        trigger = conditions_met(conditions, tr.triggers, tr.negated_triggers, tr.trigger_combiner)
        blocker = conditions_met(conditions, tr.blockers, tr.negated_blockers, tr.blocker_combiner)
        if trigger and not blocker:
            return tr.new_state
    return state


@dataclass(frozen=True)
class SupervisorParams:
    preflight_timeout_ms: int = 30000  # PREFLIGHT_TIMEOUT_MS, platform_defaults.h L175-177
    landing_timeout_ms: int = 3000  # LANDING_TIMEOUT_MS, L180-182
    arming_spinup_timeout_ms: int = 2000  # ARMING_SPINUP_TIMEOUT_MS, L185-187
    crash_detection_gs: float = 0.0  # CONFIG_SUPERVISOR_CRASH_DETECTION_G default 0 (Kconfig)
    rpm_check_min: int = 1000  # CONFIG_MOTORS_ARMING_RPM_MIN
    rpm_check_max: int = 3500  # CONFIG_MOTORS_ARMING_RPM_MAX
    rpm_check_duration_ms: int = 200  # CONFIG_MOTORS_ARMING_RPM_DURATION_MS
    motors_not_responding_rpm: int = 500  # CONFIG_MOTORS_RPM_NOT_RESPONDING_THRESHOLD
    tumble_check_enabled: bool = True  # SUPERVISOR_TUMBLE_CHECK_ENABLE, L151-153
    tumble_tilt_acc_z: float = 0.5  # g, "60 degrees tilt (when stationary)", L156-158
    tumble_tilt_time_ms: int = 1000  # L161-163
    tumble_upside_down_acc_z: float = -0.2  # g, L165-167
    tumble_upside_down_time_ms: int = 100  # L170-172
    is_flying_hysteresis_ms: int = 2000  # IS_FLYING_HYSTERESIS_THRESHOLD, SV L56
    commander_wdt_stabilize_ms: int = 500  # COMMANDER_WDT_TIMEOUT_STABILIZE, SV L58
    commander_wdt_shutdown_ms: int = 2000  # COMMANDER_WDT_TIMEOUT_SHUTDOWN, SV L59
    idle_thrust: int = 7000  # powerDistributionGetIdleThrust (arming required)
    auto_arming: bool = False  # CONFIG_MOTORS_REQUIRE_ARMING=y on cf21bl, SV L61-65


MOTORS_RPM_INVALID = 65535

_CAN_FLY = (S.READY_TO_FLY, S.FLYING, S.WARNING_LEVEL_OUT, S.LANDED)
_MOTORS_ALLOWED = (S.ARMING,) + _CAN_FLY
_KEEP_ARMED = (S.ARMING, S.READY_TO_FLY, S.FLYING, S.WARNING_LEVEL_OUT, S.LANDED)


class Supervisor:
    def __init__(self, params: SupervisorParams | None = None):
        self.p = params or SupervisorParams()
        self.state = S.NOT_INITIALIZED
        self.is_arming_activated = False
        self.is_crashed = False
        self.is_tumbled = False
        self.is_flying_flag = False
        self.param_emergency_stop = False  # param stabilizer.stop
        self.emergency_stop_requested = False  # crtp_supervisor.c L48: latched until reboot
        self.initial_tumble_tick = 0
        self.latest_thrust_tick = 0
        self.latest_arming_tick = 0
        self.arming_spinup_start_tick = 0
        self.all_motors_in_range_start_tick = 0
        self.motors_not_responding_start_tick = 0
        self.latest_landing_tick = 0
        self.latest_conditions = 0
        self.info_bitfield = 0
        self.acc_norm = 1.0

    # ------------------------------------------------------------------ queries (SV L132-164)
    def can_fly(self) -> bool:
        return self.state in _CAN_FLY

    def can_arm(self) -> bool:
        return self.state == S.PRE_FLIGHT_CHECKS_PASSED

    def is_armed(self) -> bool:
        return self.is_arming_activated

    def is_locked(self) -> bool:
        return self.state == S.LOCKED

    def motors_allowed_to_run(self) -> bool:
        """supervisorAreMotorsAllowedToRun, SV L644-651."""
        return self.state in _MOTORS_ALLOWED

    # ------------------------------------------------------------------ requests
    def request_arming(self, do_arm: bool) -> bool:
        """supervisorRequestArming, SV L262-273: arming only from pre-flight-checks-passed."""
        if do_arm == self.is_arming_activated:
            return True
        if do_arm and not self.can_arm():
            return False
        self.is_arming_activated = do_arm
        return True

    def request_crash_recovery(self, do_recovery: bool) -> bool:
        """supervisorRequestCrashRecovery, SV L192-205."""
        if do_recovery and not self.is_crashed:
            return True
        if do_recovery and self.is_crashed and not self.is_tumbled:
            self.is_crashed = False
            return True
        if not do_recovery:
            self.is_crashed = True
            return True
        return False

    def request_emergency_stop(self) -> None:
        """crtp_supervisor.c CMD_EMERGENCY_STOP (L150-152): latched."""
        self.emergency_stop_requested = True

    # ------------------------------------------------------------------ condition checks
    def _is_flying_check(self, tick: int, motor_ratios) -> bool:
        """isFlyingCheck, SV L278-301: any motor above idle; 2 s hysteresis."""
        if any(r > self.p.idle_thrust for r in motor_ratios):
            self.latest_thrust_tick = tick
        return self.latest_thrust_tick != 0 and \
            (tick - self.latest_thrust_tick) < self.p.is_flying_hysteresis_ms

    def _is_tumbled_check(self, acc_g, tick: int) -> bool:
        """isTumbledCheck, SV L311-359 (acc in g, the filtered sensorData.acc)."""
        ax, ay, az = acc_g
        self.acc_norm = (ax * ax + ay * ay + az * az) ** 0.5
        if self.p.crash_detection_gs > 0.0 and abs(self.acc_norm - 1.0) > self.p.crash_detection_gs:
            return True
        if abs(az) < 0.1 and abs(ay) < 0.1 and abs(ax) < 0.1:  # free falling is OK
            self.initial_tumble_tick = 0
        if az < self.p.tumble_tilt_acc_z:
            if self.initial_tumble_tick == 0:
                self.initial_tumble_tick = tick
            tumbled_for = tick - self.initial_tumble_tick
            if az < self.p.tumble_upside_down_acc_z and \
                    tumbled_for > self.p.tumble_upside_down_time_ms:
                return True
            if tumbled_for > self.p.tumble_tilt_time_ms:
                return True
        else:
            self.initial_tumble_tick = 0
        return False

    def _rpm_at_arming_valid(self, tick: int, rpms) -> bool:
        """isRPMatArmingValid, SV L208-229."""
        if any(r < self.p.rpm_check_min or r > self.p.rpm_check_max for r in rpms):
            self.all_motors_in_range_start_tick = 0
            return False
        if self.all_motors_in_range_start_tick == 0:
            self.all_motors_in_range_start_tick = tick
        return tick - self.all_motors_in_range_start_tick >= self.p.rpm_check_duration_ms

    def _motors_not_responding(self, tick: int, rpms) -> bool:
        """isMotorsNotResponding, SV L231-259."""
        if not self.can_fly():
            self.motors_not_responding_start_tick = 0
            return False
        failing = any(r != 0 and r != MOTORS_RPM_INVALID and r < self.p.motors_not_responding_rpm
                      for r in rpms)
        if not failing:
            self.motors_not_responding_start_tick = 0
            return False
        if self.motors_not_responding_start_tick == 0:
            self.motors_not_responding_start_tick = tick
        return tick - self.motors_not_responding_start_tick >= self.p.rpm_check_duration_ms

    def _conditions(self, tick, acc_g, setpoint_timestamp, motor_ratios, rpms) -> int:
        """updateAndPopulateConditions, SV L461-538."""
        c = 0
        if self.is_arming_activated:
            c |= CB_ARMED
        if self._is_flying_check(tick, motor_ratios):
            c |= CB_IS_FLYING
        if self._is_tumbled_check(acc_g, tick) and self.p.tumble_check_enabled:
            c |= CB_IS_TUMBLED
        age = tick - setpoint_timestamp
        if age > self.p.commander_wdt_stabilize_ms:
            c |= CB_COMMANDER_WDT_WARNING
        if age > self.p.commander_wdt_shutdown_ms:
            c |= CB_COMMANDER_WDT_TIMEOUT
        if self.emergency_stop_requested or self.param_emergency_stop:
            c |= CB_EMERGENCY_STOP
        if self.is_crashed:
            c |= CB_CRASHED
        if self.state == S.READY_TO_FLY and \
                tick - self.latest_arming_tick > self.p.preflight_timeout_ms:
            c |= CB_PREFLIGHT_TIMEOUT
        if self.latest_landing_tick != 0 and \
                tick - self.latest_landing_tick > self.p.landing_timeout_ms:
            c |= CB_LANDING_TIMEOUT
        if self.state == S.ARMING and self._rpm_at_arming_valid(tick, rpms):
            c |= CB_RPM_AT_ARMING_VALID
        if self._motors_not_responding(tick, rpms):
            c |= CB_MOTORS_NOT_RESPONDING
        if self.state == S.ARMING and self.arming_spinup_start_tick != 0 and \
                tick - self.arming_spinup_start_tick > self.p.arming_spinup_timeout_ms:
            c |= CB_SPINUP_TIMEOUT
        return c

    def _post_transition(self, previous: SupervisorState, tick: int) -> None:
        """postTransitionActions, SV L372-457."""
        new = self.state
        if new == S.ARMING:
            self.arming_spinup_start_tick = tick
        else:
            self.arming_spinup_start_tick = 0
        self.all_motors_in_range_start_tick = 0
        self.motors_not_responding_start_tick = 0
        if new == S.READY_TO_FLY:
            self.latest_arming_tick = tick
        if new == S.LANDED:
            self.latest_landing_tick = tick
        if new == S.CRASHED:
            self.request_crash_recovery(False)
        if new not in _KEEP_ARMED:
            self.request_arming(False)
        if self.p.auto_arming and new == S.PRE_FLIGHT_CHECKS_PASSED:
            self.request_arming(True)

    # ------------------------------------------------------------------ the 25 Hz update
    def update(self, tick: int, acc_g, setpoint_timestamp: int, motor_ratios, rpms,
               planner_state: TrajectoryState = TrajectoryState.IDLE,
               trajectory_finished: bool = True) -> None:
        """supervisorUpdate, SV L588-610 (runs when tick % 40 == 0)."""
        if tick % (RATE_MAIN_LOOP // RATE_SUPERVISOR_HZ) != 0:
            return
        conditions = self._conditions(tick, acc_g, setpoint_timestamp, motor_ratios, rpms)
        new = state_update(self.state, conditions)
        if new != self.state:
            previous, self.state = self.state, new
            self._post_transition(previous, tick)
        self.latest_conditions = conditions
        self._update_log_data(conditions, planner_state, trajectory_finished)

    def _update_log_data(self, conditions, planner_state, trajectory_finished) -> None:
        """updateLogData, SV L540-586: the supervisor.info bitfield."""
        self.is_flying_flag = self.state in (S.FLYING, S.WARNING_LEVEL_OUT)
        self.is_tumbled = bool(conditions & CB_IS_TUMBLED)
        bits = 0
        if self.can_arm():
            bits |= 0x0001
        if self.is_armed():
            bits |= 0x0002
        if self.p.auto_arming:
            bits |= 0x0004
        if self.can_fly():
            bits |= 0x0008
        if self.is_flying_flag:
            bits |= 0x0010
        if self.is_tumbled:
            bits |= 0x0020
        if self.state == S.LOCKED:
            bits |= 0x0040
        if self.is_crashed:
            bits |= 0x0080
        if (int(planner_state) & int(TrajectoryState.FLYING)) == int(TrajectoryState.FLYING):
            bits |= 0x0100  # high-level control active (includes landing)
        if trajectory_finished:
            bits |= 0x0200
        if planner_state == TrajectoryState.DISABLED:
            bits |= 0x0400
        if conditions & CB_DECK_FAULT:
            bits |= 0x0800
        self.info_bitfield = bits

    # ------------------------------------------------------------------ setpoint override
    def override_setpoint(self, setpoint: Setpoint) -> Setpoint:
        """supervisorOverrideSetpoint, SV L612-642."""
        if self.state in (S.ARMING, S.READY_TO_FLY, S.LANDED, S.FLYING):
            return setpoint
        if self.state == S.WARNING_LEVEL_OUT:
            m = setpoint.mode
            mode = SetpointMode(STAB_DISABLE, STAB_DISABLE, m.z, STAB_ABS, STAB_ABS,
                                STAB_VELOCITY, m.quat)
            rate = (setpoint.attitude_rate[0], setpoint.attitude_rate[1], 0.0)
            return replace(setpoint, mode=mode, roll_deg=0.0, pitch_deg=0.0, attitude_rate=rate)
        return Setpoint.null()

    @property
    def state_name(self) -> str:
        return STATE_NAMES[self.state]
