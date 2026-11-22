"""Firmware replica: power distribution and the PID controller cascade.

Sign conventions are the most likely source of a silent error in a controller replica, so
every axis is tested for direction (an error toward +x must speed up the rear motors, etc.).
"""

import numpy as np
import pytest

from twin_core.firmware.constants import PowerDistributionConstants
from twin_core.firmware.controller_pid import (
    ControllerPid,
    EstimatedState,
    Setpoint,
    saturate_signed_int16,
)
from twin_core.firmware.power_distribution import (
    PowerDistribution,
    legacy_mixer,
    thrust_to_vmotor,
    vmotor_to_thrust,
)

PDC = PowerDistributionConstants()
FRONT, REAR = [0, 3], [1, 2]  # M1 front-right, M2 rear-right, M3 rear-left, M4 front-left
LEFT, RIGHT = [2, 3], [0, 1]
CCW, CW = [0, 2], [1, 3]


# ---------------------------------------------------------------- mixer
def test_mixer_roll_pitch_yaw_directions():
    base = 30000.0
    m = legacy_mixer(base, 2000, 0, 0)  # positive roll command: right side down
    assert all(m[i] > base for i in LEFT) and all(m[i] < base for i in RIGHT)
    m = legacy_mixer(base, 0, 2000, 0)  # positive legacy pitch: nose up
    assert all(m[i] > base for i in FRONT) and all(m[i] < base for i in REAR)
    m = legacy_mixer(base, 0, 0, 1000)  # control.yaw (already negated) > 0
    assert all(m[i] > base for i in CCW) and all(m[i] < base for i in CW)


def test_mixer_truncates_like_c():
    assert legacy_mixer(0.0, 3, 0, 0) == [-1, -1, 1, 1]  # 3/2 = 1.5 -> 1
    assert legacy_mixer(0.0, -3, 0, 0) == [1, 1, -1, -1]  # -1.5 -> -1 (toward zero)
    assert legacy_mixer(100.7, 0, 0, 0) == [100, 100, 100, 100]


def test_saturate_signed_int16():
    assert saturate_signed_int16(1e9) == 32767
    assert saturate_signed_int16(-1e9) == -32767  # not -32768 (see firmware comment)
    assert saturate_signed_int16(-2.9) == -2


# ---------------------------------------------------------------- battery compensation and cap
@pytest.mark.parametrize("thrust_n", [0.03, 0.08, 0.12, 0.2])
def test_cubic_inversion_round_trip(thrust_n):
    vm = thrust_to_vmotor(thrust_n, PDC.vmotor2thrust)
    assert float(vmotor_to_thrust(vm, PDC.vmotor2thrust)) == pytest.approx(thrust_n, abs=1e-12)


@pytest.mark.parametrize("vbat", [3.6, 3.9, 4.2])
def test_compensated_ratio_delivers_commanded_thrust(vbat):
    """Ratio = Vm/Vbat with thrust(Vm) = command: so the motor voltage ratio*Vbat yields
    exactly the commanded thrust, whatever the battery voltage. That is the purpose."""
    pd = PowerDistribution()
    cmd = 40000.0
    ratio = pd.compensate(cmd, vbat) / 65535.0
    thrust = float(vmotor_to_thrust(ratio * vbat, PDC.vmotor2thrust))
    assert thrust == pytest.approx(cmd / 65535.0 * PDC.thrust_max, rel=1e-9)


def test_low_command_gives_zero_then_idle():
    pd = PowerDistribution()
    pd.settle_battery_filter(3.9)
    out = pd.step(thrust=2000.0, roll=0, pitch=0, yaw=0, vbat=3.9)  # 6 mN < THRUST_MIN
    assert out.compensated == [0, 0, 0, 0]
    assert out.ratio == [PDC.idle_thrust] * 4
    assert out.dshot == [PDC.idle_thrust >> 5] * 4  # 218


def test_cap_reduces_all_motors_equally_on_a_low_battery():
    pd = PowerDistribution()
    pd.settle_battery_filter(3.1)
    out = pd.step(thrust=62000.0, roll=0, pitch=12000, yaw=0, vbat=3.1)
    assert out.capped and max(out.ratio) == 65535
    diffs_before = np.diff(out.compensated)
    diffs_after = np.diff(out.ratio)
    np.testing.assert_array_equal(diffs_before, diffs_after)  # attitude authority kept


def test_full_battery_absorbs_mixer_overshoot_without_capping():
    """The cap acts after compensation: a mixed command above 65535 (0.2075 N on the front
    motors) still fits within 100 % duty on a 3.7 V battery, so nothing is capped. Thrust
    saturation therefore depends on the battery state."""
    pd = PowerDistribution()
    pd.settle_battery_filter(3.7)
    out = pd.step(thrust=62000.0, roll=0, pitch=12000, yaw=0, vbat=3.7)
    assert max(out.mixed) > 65535
    assert not out.capped and max(out.ratio) < 65535


def test_dshot_conversion():
    pd = PowerDistribution()
    assert [r >> 5 for r in (65535, 7000)] == [2047, 218]
    pd.settle_battery_filter(3.9)
    out = pd.step(thrust=45000.0, roll=0, pitch=0, yaw=0, vbat=3.9)
    assert out.dshot == [r >> 5 for r in out.ratio]


def test_battery_filter_time_constant():
    """b = 0.01 per 1 kHz tick: about 63 % of a voltage step after 100 ticks."""
    pd = PowerDistribution()
    pd.settle_battery_filter(4.2)
    for _ in range(100):
        pd.step(thrust=30000.0, roll=0, pitch=0, yaw=0, vbat=3.2)
    assert (4.2 - pd.supply_voltage) / 1.0 == pytest.approx(1 - 0.99**100, rel=1e-9)


# ---------------------------------------------------------------- controller directions
def level_state(pos=(0.0, 0.0, 1.0), yaw=0.0):
    return EstimatedState(position=pos, velocity=(0.0, 0.0, 0.0), roll_deg=0.0, pitch_deg=0.0,
                          yaw_deg=yaw)


def run_controller(setpoint, state, n_ticks=20, hover=45000.0):
    ctl = ControllerPid()
    ctl.initialize_hover(level_state(), hover)
    control = None
    for tick in range(1, n_ticks + 1):
        control = ctl.step(tick, setpoint, state, (0.0, 0.0, 0.0))
    return ctl, legacy_mixer(control.thrust, control.roll, control.pitch, control.yaw)


def test_hover_with_zero_error_is_steady():
    ctl, m = run_controller(Setpoint((0.0, 0.0, 1.0)), level_state(), n_ticks=200)
    assert m == [45000] * 4


def test_position_error_plus_x_tilts_nose_down():
    ctl, m = run_controller(Setpoint((0.5, 0.0, 1.0)), level_state())
    assert ctl.att_desired[1] < 0  # legacy pitch negative = nose down
    assert all(m[i] > m[j] for i in REAR for j in FRONT)  # rear pushes up


def test_position_error_plus_y_rolls_left_side_down():
    ctl, m = run_controller(Setpoint((0.0, 0.5, 1.0)), level_state())
    assert ctl.att_desired[0] < 0
    assert all(m[i] > m[j] for i in RIGHT for j in LEFT)


def test_yaw_error_spins_up_clockwise_rotors():
    """Positive (counter-clockwise) yaw needs more drag torque from the CW rotors M2, M4."""
    ctl, m = run_controller(Setpoint((0.0, 0.0, 1.0), yaw_deg=10.0), level_state())
    assert all(m[i] > m[j] for i in CW for j in CCW)


def test_climb_error_raises_thrust_and_respects_limits():
    ctl, m = run_controller(Setpoint((0.0, 0.0, 2.0)), level_state())
    assert ctl.actuator_thrust > 45000.0
    ctl, m = run_controller(Setpoint((0.0, 0.0, -50.0)), level_state(), hover=30000.0)
    assert ctl.actuator_thrust == 20000.0  # PID_VEL_THRUST_MIN floor


def test_tilt_command_is_limited_to_20_deg():
    ctl, _ = run_controller(Setpoint((100.0, 0.0, 1.0)), level_state(), n_ticks=50)
    assert ctl.att_desired[1] == pytest.approx(-20.0)


def test_position_loop_runs_only_every_10_ticks():
    ctl = ControllerPid()
    ctl.initialize_hover(level_state(), 45000.0)
    sp = Setpoint((0.1, 0.0, 1.0))  # small error: the 20 deg tilt limit must not saturate
    seen = []
    for tick in range(1, 21):
        ctl.step(tick, sp, level_state(), (0.0, 0.0, 0.0))
        seen.append(ctl.att_desired[1])
    changed = [i + 1 for i in range(1, 20) if seen[i] != seen[i - 1]]
    assert changed == [10, 20]
