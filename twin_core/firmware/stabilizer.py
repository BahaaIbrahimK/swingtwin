"""Replica of one stabilizer-loop iteration (firmware 2026.08, ``src/modules/src/stabilizer.c``
L317-384), the 1 kHz loop that ties the firmware together:

    canFly = supervisorCanFly();  crtpCommanderBlock(!canFly);              L332-333
    if canFly and HL setpoint ready (100 Hz): commanderSetSetpoint(HL)      L335-337
    commanderGetSetpoint(&setpoint)                                          L338
    if !canFly: setpoint = {0}                                               L340-343
    supervisorUpdate(sensors, setpoint)            (25 Hz)                   L347
    supervisorOverrideSetpoint(&setpoint)                                    L354
    controller(&control, setpoint, sensors, state)                           L356
    if supervisorAreMotorsAllowedToRun(): controlMotors(); else motorsStop() L360-367

The state estimator is outside (the simulation supplies ``state``), and only the high-level
commander feeds the commander (no low-level CRTP setpoints), so the commander priority logic of
commander.c reduces to "the latest HL setpoint, stamped with the tick it was set".
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .constants import FirmwareConstants
from .controller_pid import Control, ControllerPid, EstimatedState, Setpoint
from .hl_commander import HighLevelCommander
from .power_distribution import MotorOutput, PowerDistribution
from .supervisor import Supervisor, SupervisorParams


@dataclass
class StabilizerOutput:
    setpoint: Setpoint  # what the controller used (after the supervisor override)
    control: Control
    ratio: list  # motor.m1..m4 (uint16), 0 when the motors are stopped
    dshot: list  # DShot throttle sent to each ESC
    motors_running: bool  # supervisorAreMotorsAllowedToRun
    capped: bool
    power: MotorOutput | None  # full motor-path output when the motors ran


class Stabilizer:
    def __init__(self, firmware: FirmwareConstants | None = None,
                 supervisor: SupervisorParams | None = None):
        self.fw = firmware or FirmwareConstants()
        self.controller = ControllerPid(self.fw.controller)
        self.power = PowerDistribution(self.fw.power)
        self.hl = HighLevelCommander()
        self.supervisor = Supervisor(supervisor or SupervisorParams(
            idle_thrust=self.fw.power.idle_thrust))
        self.commander_setpoint = Setpoint.null()  # commander.c L59-61: queue starts null
        self.motor_ratios = [0, 0, 0, 0]  # motorsGetRatio, read by the supervisor
        self.last: StabilizerOutput | None = None

    def step(self, tick: int, acc_g, gyro_dps, state: EstimatedState, rpms,
             vbat: float) -> StabilizerOutput:
        t = tick / 1000.0  # usecTimestamp() / 1e6
        sup = self.supervisor
        can_fly = sup.can_fly()
        self.hl.block(not can_fly)
        if can_fly:
            sp = self.hl.get_setpoint(state.position, state.velocity, state.yaw_deg, tick, t)
            if sp is not None:
                sp.timestamp = tick  # commanderSetSetpoint, commander.c L81-85
                self.commander_setpoint = sp
        setpoint = self.commander_setpoint if can_fly else Setpoint.null()
        sup.update(tick, acc_g, setpoint.timestamp, self.motor_ratios, rpms,
                   self.hl.state, self.hl.is_trajectory_finished(t))
        setpoint = sup.override_setpoint(replace(setpoint))
        control = self.controller.step(tick, setpoint, state, gyro_dps)
        if sup.motors_allowed_to_run():
            out = self.power.step(control.thrust, control.roll, control.pitch, control.yaw, vbat)
            ratio, dshot, capped = out.ratio, out.dshot, out.capped
        else:  # motorsStop (motors.c L378-391): ratio 0, DShot 0
            out, ratio, dshot, capped = None, [0, 0, 0, 0], [0, 0, 0, 0], False
        self.motor_ratios = ratio
        self.last = StabilizerOutput(setpoint, replace(control), ratio, dshot,
                                     sup.motors_allowed_to_run(), capped, out)
        return self.last
