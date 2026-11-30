"""A virtual Crazyflie 2.1 Brushless that can be flown from the ground: arm, take off, go to,
land, emergency stop, and uploaded Poly4D trajectories (trajectory memory, define, start).
One 1 kHz tick at a time, in the firmware's order:

    sensors (IMU through the firmware filters, DShot RPM telemetry) -> state estimate
    -> commands received since the last tick (CRTP: high-level commander, supervisor, params)
    -> stabilizer loop (twin_core.firmware.stabilizer: supervisor, HL commander, PID, motors)
    -> ESC/motor -> physics (twin_core.models.hybrid: contact, slack/taut cable)

It reuses the Step 2 models unchanged (``FlightSimulator`` is the same loop without the ground,
the supervisor and the commander); ``tests/test_crazyflie_sim.py`` checks that both give the
same flight once airborne.

Commands may come from another thread (the SwingSim server): every public command and ``step``
take ``self.lock``, so a command is always applied between two ticks, as a CRTP packet would be.
Command time is the Crazyflie clock of the last completed tick (``tick`` ms since boot).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace

import numpy as np

from twin_core.firmware.constants import FirmwareConstants
from twin_core.firmware.controller_pid import Setpoint
from twin_core.firmware.hl_commander import pack_poly4d
from twin_core.firmware.planner import TrajectoryState
from twin_core.firmware.stabilizer import Stabilizer
from twin_core.firmware.supervisor import STATE_NAMES, SupervisorParams, SupervisorState
from twin_core.models.actuators import EscMotorModel
from twin_core.models.dynamics import OMEGA, P, Q, V, W
from twin_core.models.hybrid import HybridDynamics
from twin_core.models.params import GRAVITY, ModelConfig, PayloadParams
from twin_core.models.rotation import quat_to_euler_rpy
from twin_core.sensors.models import ImuModel, RpmSensor, SensorNoise, StateEstimatorModel
from twin_core.sim.simulator import SimOptions

RPM_PER_RAD_S = 60.0 / (2.0 * math.pi)
SS = SupervisorState


class CommandRejected(RuntimeError):
    pass


@dataclass(frozen=True)
class ParamSpec:
    name: str
    ctype: str
    read_only: bool = False


class CrazyflieSim:
    def __init__(self, config: ModelConfig, options: SimOptions | None = None,
                 firmware: FirmwareConstants | None = None,
                 supervisor: SupervisorParams | None = None):
        if config.ground is None:
            raise ValueError("the config needs a 'ground' section to fly from the floor")
        self.config = config
        self.opt = options or SimOptions()
        self.fw = firmware or FirmwareConstants()
        self.sup_params = supervisor
        self.dt = 1.0 / self.fw.controller.main_rate_hz
        self.lock = threading.RLock()
        self.listeners = []  # callables f(sim) run after every tick (log blocks, recorders)
        self.command_log: list[dict] = []
        self.reset_on_ground()

    # ================================================================== lifecycle
    def _build(self) -> None:
        cfg = self.config
        self.dyn = HybridDynamics(cfg.vehicle, cfg.payload, cfg.ground)
        self.esc = EscMotorModel(cfg.vehicle, self.fw.power.vmotor2thrust, self.opt.thrust_scale)
        self.rng = np.random.default_rng(self.opt.seed)
        n = self.opt.noise
        self.imu = ImuModel(n, self.rng, 1.0 / self.dt)
        self.rpm_sensor = RpmSensor(n, self.rng)
        self.est = StateEstimatorModel(n, self.rng, self.dt)
        self.stab = Stabilizer(self.fw, self.sup_params)
        self.tick = 0
        self.command_log = []
        self.vbat = self.opt.vbat
        # rotor-wake forcing of the bead while flying (as FlightSimulator: force std per tick
        # m_p L sqrt(q / dt)); its own generator, so q = 0 leaves every other draw unchanged
        q, pay = self.opt.payload_turbulence_q, cfg.payload
        if q < 0:
            raise ValueError("payload_turbulence_q must be non-negative")
        self._turb_std = (pay.mass * pay.cable_length * math.sqrt(q / self.dt)
                          if pay is not None and q > 0 else 0.0)
        self._turb_rng = np.random.default_rng((self.opt.seed, 7919))

    def _settle_sensors(self) -> None:
        _, aux = self.dyn.derivatives(self.x, self.x[OMEGA])
        self.aux = aux
        self.imu.settle(aux.specific_force_body, self.x[W])
        self.acc_g, self.gyro_dps = list(self.imu.acc_g), list(self.imu.gyro_dps)
        self.state = self.est.update(self.x[P], self.x[V], self.x[Q])
        self.rpms = self.rpm_sensor.read(self.x[OMEGA])
        self.omega_cmd = self.x[OMEGA].copy()
        self.out = None

    def reset_on_ground(self, xy=(0.0, 0.0), yaw: float = 0.0, bead_offset=(-0.04, 0.0)) -> None:
        """Reboot: the drone sits disarmed on its legs, motors stopped, bead on the floor."""
        with self.lock:
            self._build()
            self.bead_offset = tuple(bead_offset)
            self.x = self.dyn.rest_on_ground(xy, yaw, bead_offset)
            self._settle_sensors()

    def reset_hover(self, position=(0.0, 0.0, 1.0)) -> None:
        """Start already flying in steady hover under the high-level commander (the Step 2
        ``FlightSimulator.reset`` initial condition), armed, supervisor in Flying."""
        with self.lock:
            self._build()
            self.x = self.dyn.hover_state(position=position)
            self._settle_sensors()
            st = self.stab
            hover_cmd = self.config.vehicle.mass + (self.config.payload.mass
                                                    if self.config.payload else 0.0)
            hover_cmd = hover_cmd * GRAVITY / 4.0 / self.fw.power.thrust_max * 65535.0
            st.controller.initialize_hover(self.state, hover_cmd)
            st.power.settle_battery_filter(self.vbat)
            st.supervisor.state = SS.FLYING
            st.supervisor.is_arming_activated = True
            st.commander_setpoint = Setpoint(tuple(float(v) for v in position), 0.0)
            hl = st.hl
            hl.pos = np.array(position, dtype=float)
            hl.planner.go_to_from(_rest_eval(position), False, False, position, 0.0, 1.0, 0.0)

    # ================================================================== commands (CRTP side)
    def _record(self, kind: str, result, **args) -> None:
        self.command_log.append({"t_cf_ms": int(self.tick), "type": kind, **args,
                                 "result": result})

    @property
    def t(self) -> float:
        return self.tick * self.dt

    def arm(self, do_arm: bool = True) -> bool:
        """supervisor CMD_ARM_SYSTEM (cflib ``cf.supervisor.send_arming_request``)."""
        with self.lock:
            ok = self.stab.supervisor.request_arming(bool(do_arm))
            self._record("arm" if do_arm else "disarm", bool(ok))
            return ok

    def emergency_stop(self) -> None:
        """supervisor CMD_EMERGENCY_STOP: motors stop, the supervisor locks (reboot = reset)."""
        with self.lock:
            self.stab.supervisor.request_emergency_stop()
            self._record("emergency_stop", 0)

    def crash_recovery(self) -> bool:
        with self.lock:
            ok = self.stab.supervisor.request_crash_recovery(True)
            self._record("crash_recovery", bool(ok))
            return ok

    def takeoff(self, height: float, duration: float, yaw: float | None = 0.0) -> int:
        """HL COMMAND_TAKEOFF_2 as cflib sends it (yaw None = keep the current yaw)."""
        with self.lock:
            r = self.stab.hl.takeoff(height, duration, self.t, yaw or 0.0, yaw is None)
            self._record("takeoff", r, height=height, duration_s=duration, yaw=yaw)
            return r

    def land(self, height: float, duration: float, yaw: float | None = 0.0) -> int:
        with self.lock:
            r = self.stab.hl.land(height, duration, self.t, yaw or 0.0, yaw is None)
            self._record("land", r, height=height, duration_s=duration, yaw=yaw)
            return r

    def go_to(self, x: float, y: float, z: float, yaw: float, duration: float,
              relative: bool = False, linear: bool = False) -> int:
        with self.lock:
            r = self.stab.hl.go_to(x, y, z, yaw, duration, self.t, relative, linear)
            self._record("go_to", r, x=x, y=y, z=z, yaw=yaw, duration_s=duration,
                         relative=bool(relative), linear=bool(linear))
            return r

    def stop(self) -> int:
        """HL COMMAND_STOP: planner idle, null setpoint, motors to idle thrust (or off)."""
        with self.lock:
            r = self.stab.hl.stop()
            self._record("stop", r)
            return r

    def hold(self, duration: float = 1.0) -> int:
        """Hover in place: go_to the current position estimate with the current yaw (a plain
        HL stop() would cut the motors). Planned from the current setpoint, so it brakes
        smoothly."""
        with self.lock:
            p = self.state.position
            yaw = math.radians(self.state.yaw_deg)
            r = self.stab.hl.go_to(p[0], p[1], p[2], yaw, duration, self.t)
            self._record("hold", r, x=p[0], y=p[1], z=p[2], yaw=yaw, duration_s=duration)
            return r

    # ------------------------------------------------------------------ uploaded trajectories
    MEM_WRITE_CHUNK = 24  # bytes per CRTP memory-write packet (cflib _WriteRequest.MAX_DATA_LENGTH)

    @property
    def trajectory_memory_size(self) -> int:
        """Size of the MEM_TYPE_TRAJ memory as the memory TOC reports it (4096 B)."""
        return self.stab.hl.trajectory_mem_size()

    def mem_write(self, addr: int, data: bytes) -> bool:
        """One CRTP memory-write packet to the trajectory memory (crtp_mem.c memWriteProcess
        L222-240): True = STATUS_OK, False = EIO (the write would pass the end; nothing is
        written)."""
        with self.lock:
            ok = self.stab.hl.write_trajectory(addr, bytes(data))
            self._record("mem_write", bool(ok), addr=int(addr), length=len(data))
            return ok

    def mem_read(self, addr: int, length: int) -> bytes | None:
        with self.lock:
            return self.stab.hl.read_trajectory(addr, length)

    def upload_trajectory(self, pieces, start_addr: int = 0) -> bool:
        """Write Poly4D pieces as cflib's ``TrajectoryMemory.write_data_sync`` does: packed back
        to back from ``start_addr`` and sent in 24-byte packets; the first refused packet stops
        the upload (earlier packets stay written). ``pieces`` are objects with ``duration`` and
        x/y/z/yaw coefficient sequences (``RouteSpec.poly4d_pieces()``), or cflib-style
        ``Poly4D`` objects with ``pack()``."""
        data = b"".join(_piece_bytes(p) for p in pieces)
        with self.lock:
            for k in range(0, len(data), self.MEM_WRITE_CHUNK):
                if not self.mem_write(start_addr + k, data[k:k + self.MEM_WRITE_CHUNK]):
                    return False
            return True

    def define_trajectory(self, trajectory_id: int, offset: int, n_pieces: int,
                          trajectory_type: int = 0) -> int:
        """HL COMMAND_DEFINE_TRAJECTORY (cflib ``define_trajectory``)."""
        with self.lock:
            r = self.stab.hl.define_trajectory(trajectory_id, offset, n_pieces, trajectory_type)
            self._record("define_trajectory", r, trajectory_id=int(trajectory_id),
                         offset=int(offset), n_pieces=int(n_pieces),
                         trajectory_type=int(trajectory_type))
            return r

    def start_trajectory(self, trajectory_id: int, time_scale: float = 1.0,
                         relative_position: bool = False, relative_yaw: bool = False,
                         reversed: bool = False) -> int:
        """HL COMMAND_START_TRAJECTORY_2 (cflib ``start_trajectory``)."""
        with self.lock:
            r = self.stab.hl.start_trajectory(trajectory_id, time_scale, bool(relative_position),
                                              bool(relative_yaw), bool(reversed), self.t)
            self._record("start_trajectory", r, trajectory_id=int(trajectory_id),
                         time_scale=float(time_scale), relative_position=bool(relative_position),
                         relative_yaw=bool(relative_yaw), reversed=bool(reversed))
            return r

    # ------------------------------------------------------------------ parameters
    PARAMS = {
        "posCtlPid.xVelMax": ParamSpec("posCtlPid.xVelMax", "float"),
        "posCtlPid.yVelMax": ParamSpec("posCtlPid.yVelMax", "float"),
        "posCtlPid.zVelMax": ParamSpec("posCtlPid.zVelMax", "float"),
        "posCtlPid.thrustBase": ParamSpec("posCtlPid.thrustBase", "uint16_t"),
        "posCtlPid.thrustMin": ParamSpec("posCtlPid.thrustMin", "uint16_t"),
        "posCtlPid.rLimit": ParamSpec("posCtlPid.rLimit", "float"),
        "posCtlPid.pLimit": ParamSpec("posCtlPid.pLimit", "float"),
        "stabilizer.controller": ParamSpec("stabilizer.controller", "uint8_t", read_only=True),
        "stabilizer.estimator": ParamSpec("stabilizer.estimator", "uint8_t", read_only=True),
        "stabilizer.stop": ParamSpec("stabilizer.stop", "uint8_t"),
        "hlCommander.vtoff": ParamSpec("hlCommander.vtoff", "float"),
        "hlCommander.vland": ParamSpec("hlCommander.vland", "float"),
        "powerDist.idleThrust": ParamSpec("powerDist.idleThrust", "uint32_t", read_only=True),
        "supervisor.tmblChckEn": ParamSpec("supervisor.tmblChckEn", "uint8_t"),
        "commander.enHighLevel": ParamSpec("commander.enHighLevel", "uint8_t"),
    }
    _CONTROLLER_FIELDS = {"posCtlPid.xVelMax": "x_vel_max", "posCtlPid.yVelMax": "y_vel_max",
                          "posCtlPid.zVelMax": "z_vel_max", "posCtlPid.thrustBase": "thrust_base",
                          "posCtlPid.thrustMin": "thrust_min", "posCtlPid.rLimit": "r_limit_deg",
                          "posCtlPid.pLimit": "p_limit_deg"}

    def get_param(self, name: str):
        with self.lock:
            st = self.stab
            if name in self._CONTROLLER_FIELDS:
                return getattr(st.controller.c, self._CONTROLLER_FIELDS[name])
            return {
                "stabilizer.controller": 1,  # PID (the only controller replicated)
                "stabilizer.estimator": 2,  # Kalman (represented by the estimate model)
                "stabilizer.stop": int(st.supervisor.param_emergency_stop),
                "hlCommander.vtoff": st.hl.default_takeoff_velocity,
                "hlCommander.vland": st.hl.default_landing_velocity,
                "powerDist.idleThrust": st.power.c.idle_thrust,
                "supervisor.tmblChckEn": int(st.supervisor.p.tumble_check_enabled),
                "commander.enHighLevel": 1,
            }[name]

    def set_param(self, name: str, value) -> None:
        with self.lock:
            spec = self.PARAMS.get(name)
            if spec is None:
                raise KeyError(f"parameter {name} is not in the simulated TOC")
            if spec.read_only:
                if name == "stabilizer.controller" and int(value) in (0, 1):
                    return  # auto-select resolves to PID on this platform
                raise CommandRejected(f"{name} is fixed in the simulator")
            st = self.stab
            if name in self._CONTROLLER_FIELDS:
                v = float(value)
                st.controller.c = replace(st.controller.c, **{self._CONTROLLER_FIELDS[name]: v})
            elif name == "stabilizer.stop":
                st.supervisor.param_emergency_stop = bool(int(value))
            elif name == "hlCommander.vtoff":
                st.hl.default_takeoff_velocity = float(value)
            elif name == "hlCommander.vland":
                st.hl.default_landing_velocity = float(value)
            elif name == "supervisor.tmblChckEn":
                st.supervisor.p = replace(st.supervisor.p, tumble_check_enabled=bool(int(value)))
            self._record("param", 0, name=name, value=value)

    # ------------------------------------------------------------------ bench (not CRTP)
    def on_ground_and_disarmed(self) -> bool:
        sup = self.stab.supervisor
        return (not sup.motors_allowed_to_run()) and self.aux.leg_normal > 0.0 \
            and float(np.linalg.norm(self.x[V])) < 0.05

    def set_payload(self, payload: PayloadParams | None, bead_offset=None) -> None:
        """Change the bead (or remove it). Only on the ground with the motors stopped; the bead
        is laid on the floor next to the drone."""
        with self.lock:
            if not self.on_ground_and_disarmed():
                raise CommandRejected("change the payload only on the ground, disarmed")
            if bead_offset is not None:
                self.bead_offset = tuple(bead_offset)
            self.config = self.config.with_payload(payload)
            x_old = self.x.copy()
            self.dyn = HybridDynamics(self.config.vehicle, payload, self.config.ground)
            p = x_old[P]
            yaw = float(quat_to_euler_rpy(x_old[Q])[2])
            x = self.dyn.rest_on_ground((p[0], p[1]), yaw, self.bead_offset)  # lays the bead
            for sl in (P, V, Q, W, OMEGA):  # keep the vehicle exactly where it is
                x[sl] = x_old[sl]
            self.x = x
            _, self.aux = self.dyn.derivatives(self.x, self.omega_cmd)
            self._record("set_payload", 0, mass=None if payload is None else payload.mass,
                         cable_length=None if payload is None else payload.cable_length)

    def set_noise(self, noise: SensorNoise) -> None:
        with self.lock:
            self.opt = replace(self.opt, noise=noise)
            self.imu.noise = noise
            self.rpm_sensor.noise = noise
            self.est.noise = noise
            self._record("set_noise", 0)

    # ================================================================== the 1 kHz loop
    def step(self, n: int = 1) -> None:
        with self.lock:
            for _ in range(n):
                self._tick()

    def run(self, seconds: float) -> None:
        self.step(int(round(seconds / self.dt)))

    def _tick(self) -> None:
        self.tick += 1
        x = self.x
        if self._turb_std:
            if self.stab.supervisor.state == SS.FLYING:
                fx, fy = self._turb_std * self._turb_rng.normal(size=2)
                self.dyn.bead_force = (float(fx), float(fy), 0.0)
            else:
                self.dyn.bead_force = None
        _, aux = self.dyn.derivatives(x, self.omega_cmd)
        self.aux = aux
        acc_g, gyro_dps = self.imu.update(aux.specific_force_body, x[W])
        self.acc_g, self.gyro_dps = acc_g, gyro_dps
        self.state = self.est.update(x[P], x[V], x[Q])
        self.rpms = self.rpm_sensor.read(x[OMEGA])
        self.out = self.stab.step(self.tick, acc_g, gyro_dps, self.state, self.rpms, self.vbat)
        self.omega_cmd = self.esc.target_rotor_speed(self.out.dshot, self.vbat)
        for listener in self.listeners:
            listener(self)
        self.x, _ = self.dyn.step(x, self.omega_cmd, self.dt)

    # ================================================================== observation
    @property
    def supervisor_state(self) -> SupervisorState:
        return self.stab.supervisor.state

    @property
    def planner_state(self) -> TrajectoryState:
        return self.stab.hl.state

    def phase(self) -> str:
        """Flight phase for displays, from the supervisor and planner states."""
        s, p = self.supervisor_state, self.planner_state
        if s in (SS.LOCKED, SS.EXCEPT_FREE_FALL):
            return "LOCKED"
        if s == SS.CRASHED:
            return "CRASHED"
        if s == SS.ARMING:
            return "ARMING"
        if s == SS.READY_TO_FLY:
            return "ARMED"
        if s == SS.LANDED:
            return "LANDED"
        if s == SS.WARNING_LEVEL_OUT:
            return "LEVEL OUT"
        if s == SS.FLYING:
            if p == TrajectoryState.LANDING:
                return "LANDING"
            if p == TrajectoryState.FLYING:
                return "FLYING"
            return "MOTORS IDLE"  # planner stopped (land finished or stop()); not yet Landed
        return "DISARMED"

    def payload_position(self):
        return self.dyn.payload_position(self.x) if self.config.payload is not None else None

    def log_value(self, name: str):
        """Current value of a firmware log variable (see LOG_TOC)."""
        return LOG_TOC[name][1](self)

    def truth_row(self) -> dict:
        """Hidden truth at this tick, same columns as ``FlightSimulator`` plus contact/modes."""
        x = self.x
        roll, pitch, yaw = quat_to_euler_rpy(x[Q])
        sp = self.out.setpoint if self.out is not None else None
        spp = sp.position if sp is not None else (math.nan,) * 3
        row = {"t": self.t, "x": x[P][0], "y": x[P][1], "z": x[P][2],
               "vx": x[V][0], "vy": x[V][1], "vz": x[V][2],
               "roll": roll, "pitch": pitch, "yaw": yaw,
               "setpoint_x": spp[0], "setpoint_y": spp[1], "setpoint_z": spp[2]}
        for i in range(4):
            row[f"omega_{i + 1}"] = x[OMEGA][i]
        if self.config.payload is not None:
            th = self.dyn.swing(x)
            pp = self.dyn.payload_position(x)
            row.update({"theta_x": th[0], "theta_y": th[1], "tension": self.aux.tension,
                        "payload_x": pp[0], "payload_y": pp[1], "payload_z": pp[2],
                        "cable_taut": self.dyn.mode == "taut",
                        "bead_normal": self.aux.bead_normal})
        row.update({"leg_normal": self.aux.leg_normal,
                    "supervisor_state": int(self.supervisor_state),
                    "planner_state": int(self.planner_state)})
        return row


def _piece_bytes(piece) -> bytes:
    if hasattr(piece, "pack"):  # cflib-style Poly4D
        return bytes(piece.pack())
    return pack_poly4d(piece.duration, piece.x, piece.y, piece.z, piece.yaw)


def _rest_eval(position):
    from twin_core.firmware.planner import TrajEval

    z = np.zeros(3)
    return TrajEval(np.array(position, dtype=float), z, z.copy(), z.copy(), z.copy(), 0.0)


# ====================================================================== log TOC
def _q(i):
    return lambda s: float(s.x[Q][i])


def _est_rpy(s):
    return s.state.roll_deg, s.state.pitch_deg, s.state.yaw_deg


def _vbat(s):
    n = s.opt.noise.vbat_v
    return float(s.vbat + (s.rng.normal(0.0, n) if n else 0.0))


# name -> (firmware storage type, getter). Same names/units as the real log TOC; the four blocks
# of twin_core.sensors.log_schema are all here.
LOG_TOC = {
    "acc.x": ("float", lambda s: float(s.acc_g[0])),
    "acc.y": ("float", lambda s: float(s.acc_g[1])),
    "acc.z": ("float", lambda s: float(s.acc_g[2])),
    "gyro.x": ("float", lambda s: float(s.gyro_dps[0])),
    "gyro.y": ("float", lambda s: float(s.gyro_dps[1])),
    "gyro.z": ("float", lambda s: float(s.gyro_dps[2])),
    "motor.m1_rpm": ("uint16_t", lambda s: int(s.rpms[0])),
    "motor.m2_rpm": ("uint16_t", lambda s: int(s.rpms[1])),
    "motor.m3_rpm": ("uint16_t", lambda s: int(s.rpms[2])),
    "motor.m4_rpm": ("uint16_t", lambda s: int(s.rpms[3])),
    "motor.m1": ("uint16_t", lambda s: int(s.stab.motor_ratios[0])),
    "motor.m2": ("uint16_t", lambda s: int(s.stab.motor_ratios[1])),
    "motor.m3": ("uint16_t", lambda s: int(s.stab.motor_ratios[2])),
    "motor.m4": ("uint16_t", lambda s: int(s.stab.motor_ratios[3])),
    "pm.vbat": ("float", _vbat),
    "stateEstimate.x": ("float", lambda s: float(s.state.position[0])),
    "stateEstimate.y": ("float", lambda s: float(s.state.position[1])),
    "stateEstimate.z": ("float", lambda s: float(s.state.position[2])),
    "stateEstimate.vx": ("float", lambda s: float(s.state.velocity[0])),
    "stateEstimate.vy": ("float", lambda s: float(s.state.velocity[1])),
    "stateEstimate.vz": ("float", lambda s: float(s.state.velocity[2])),
    "stateEstimate.qx": ("float", _q(0)),
    "stateEstimate.qy": ("float", _q(1)),
    "stateEstimate.qz": ("float", _q(2)),
    "stateEstimate.qw": ("float", _q(3)),
    "stateEstimate.roll": ("float", lambda s: float(s.state.roll_deg)),
    "stateEstimate.pitch": ("float", lambda s: float(s.state.pitch_deg)),  # legacy sign
    "stateEstimate.yaw": ("float", lambda s: float(s.state.yaw_deg)),
    "ctrltarget.x": ("float", lambda s: float(s.out.setpoint.position[0]) if s.out else 0.0),
    "ctrltarget.y": ("float", lambda s: float(s.out.setpoint.position[1]) if s.out else 0.0),
    "ctrltarget.z": ("float", lambda s: float(s.out.setpoint.position[2]) if s.out else 0.0),
    "ctrltarget.yaw": ("float", lambda s: float(s.out.setpoint.yaw_deg) if s.out else 0.0),
    "stabilizer.thrust": ("float", lambda s: float(s.out.control.thrust) if s.out else 0.0),
    "supervisor.info": ("uint16_t", lambda s: int(s.stab.supervisor.info_bitfield)),
    "sys.isFlying": ("uint8_t", lambda s: int(s.stab.supervisor.is_flying_flag)),
}

__all__ = ["CrazyflieSim", "CommandRejected", "LOG_TOC", "STATE_NAMES"]
