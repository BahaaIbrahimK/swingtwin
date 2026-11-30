"""Closed-loop simulation of one Crazyflie 2.1 Brushless flight with a cable-suspended payload.

Every 1 kHz stabilizer tick, in the firmware's order:
  sensors (IMU, filtered) -> state estimate -> high-level setpoint (100 Hz) -> PID controller
  -> power distribution (mixer, battery compensation, cap, DShot) -> ESC/motor -> physics (RK4).

Outputs:
  * ``logs``: one raw table per log block, in exactly the format the radio bridge records
    from the real drone (firmware variable names and units, Crazyflie timestamps in ms).
  * ``truth``: the hidden quantities the twin must infer (swing angle, tension, payload
    position), at 100 Hz, for validation only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from twin_core.firmware.constants import FirmwareConstants
from twin_core.firmware.controller_pid import ControllerPid, Setpoint
from twin_core.firmware.power_distribution import PowerDistribution
from twin_core.models.actuators import EscMotorModel
from twin_core.models.dynamics import OMEGA, P, Q, S, V, W, CoupledDynamics, rk4_step, swing_angles
from twin_core.models.params import GRAVITY, ModelConfig
from twin_core.models.rotation import quat_to_euler_rpy
from twin_core.sensors.log_schema import BLOCKS, TIME_COL
from twin_core.sensors.models import ImuModel, RpmSensor, SensorNoise, StateEstimatorModel

# Each log block is sampled on its own timer; offset them as on the drone (ms within 10 ms).
LOG_PHASE_MS = {"imu": 1, "mot": 3, "att": 5, "kin": 7}
LOG_PERIOD_MS = 10


@dataclass(frozen=True)
class SimOptions:
    vbat: float = 3.9  # V, battery voltage (constant in v1)
    noise: SensorNoise = field(default_factory=SensorNoise)
    thrust_scale: float = 1.0  # real motor thrust / firmware thrust model
    seed: int = 0
    # Random horizontal force on the payload (rotor-wake turbulence), white, expressed as the
    # intensity q (rad^2/s^3) of the swing angular acceleration it causes: the process noise
    # the identification estimates on real flights. 0 = off (the model before lab session 2).
    payload_turbulence_q: float = 0.0


@dataclass
class SimResult:
    logs: dict[str, pd.DataFrame]
    truth: pd.DataFrame
    min_tension: float
    capped_ticks: int
    meta: dict


class FlightSimulator:
    def __init__(self, config: ModelConfig, options: SimOptions | None = None,
                 firmware: FirmwareConstants | None = None):
        self.config = config
        self.opt = options or SimOptions()
        self.fw = firmware or FirmwareConstants()
        self.dt = 1.0 / self.fw.controller.main_rate_hz
        self.dyn = CoupledDynamics(config.vehicle, config.payload)
        self.esc = EscMotorModel(config.vehicle, self.fw.power.vmotor2thrust, self.opt.thrust_scale)
        self.rng = np.random.default_rng(self.opt.seed)
        self.tick = 0
        self.x = None

    # ------------------------------------------------------------------ set-up
    @property
    def total_mass(self) -> float:
        pay = self.config.payload
        return self.config.vehicle.mass + (pay.mass if pay else 0.0)

    def hover_thrust_command(self) -> float:
        """Per-motor PWM-like command whose firmware thrust model equals a quarter of the weight."""
        per_motor = self.total_mass * GRAVITY / 4.0
        return per_motor / self.fw.power.thrust_max * 65535.0

    def reset(self, position=(0.0, 0.0, 1.0), swing=(0.0, 0.0), swing_rate=(0.0, 0.0)) -> None:
        """Start in steady hover at ``position`` (as after take-off and settling)."""
        self.tick = 0
        self.x = self.dyn.initial_state(position=position, swing=swing, swing_rate=swing_rate)
        self.ctl = ControllerPid(self.fw.controller)
        self.power = PowerDistribution(self.fw.power)
        self.power.settle_battery_filter(self.opt.vbat)
        n = self.opt.noise
        self.imu = ImuModel(n, self.rng, 1.0 / self.dt)
        self.rpm = RpmSensor(n, self.rng)
        self.est = StateEstimatorModel(n, self.rng, self.dt)
        _, aux = self.dyn.derivatives(self.x, self.x[OMEGA])
        self.imu.settle(aux.specific_force_body, self.x[W])
        state = self.est.update(self.x[P], self.x[V], self.x[Q])
        self.ctl.initialize_hover(state, self.hover_thrust_command())
        self.omega_cmd = self.x[OMEGA].copy()
        self.setpoint = Setpoint(tuple(position), 0.0)
        pay, q = self.config.payload, self.opt.payload_turbulence_q
        if q < 0:
            raise ValueError("payload_turbulence_q must be non-negative")
        # force std per tick (held over the tick): m_p L sqrt(q / dt) gives a swing angular
        # acceleration with white-noise intensity q
        self._turb_std = (pay.mass * pay.cable_length * np.sqrt(q / self.dt)
                          if pay is not None and q > 0 else 0.0)

    # ------------------------------------------------------------------ main loop
    def run(self, reference, duration: float) -> SimResult:
        """Fly for ``duration`` seconds. ``reference(t)`` returns (position, velocity, accel)
        like the trajectory objects; it is sampled at 100 Hz as the high-level commander does."""
        if self.x is None:
            raise RuntimeError("call reset() first")
        logs = {name: [] for name in LOG_PHASE_MS}
        truth = []
        min_tension = np.inf
        capped = 0
        hl_every = self.fw.controller.main_rate_hz // 100
        n_ticks = int(round(duration / self.dt))
        vbat = self.opt.vbat
        for _ in range(n_ticks):
            self.tick += 1
            t = self.tick * self.dt
            x = self.x
            ext = None
            if self._turb_std:
                fx, fy = self._turb_std * self.rng.normal(size=2)
                ext = (None, None, (float(fx), float(fy), 0.0))
            _, aux = self.dyn.derivatives(x, self.omega_cmd, ext)
            acc_g, gyro_dps = self.imu.update(aux.specific_force_body, x[W])
            state = self.est.update(x[P], x[V], x[Q])
            if self.tick % hl_every == 0:
                pos, _, _ = reference(t)
                self.setpoint = Setpoint(tuple(pos), 0.0)
            control = self.ctl.step(self.tick, self.setpoint, state, gyro_dps)
            out = self.power.step(control.thrust, control.roll, control.pitch, control.yaw, vbat)
            capped += out.capped
            self.omega_cmd = self.esc.target_rotor_speed(out.dshot, vbat)

            ms = self.tick  # Crazyflie clock: 1 tick = 1 ms
            phase = ms % LOG_PERIOD_MS
            if phase == LOG_PHASE_MS["imu"]:
                logs["imu"].append([ms, *acc_g, *gyro_dps])
            if phase == LOG_PHASE_MS["mot"]:
                vb = vbat + (self.rng.normal(0, self.opt.noise.vbat_v) if self.opt.noise.vbat_v else 0)
                logs["mot"].append([ms, *self.rpm.read(x[OMEGA]), vb])
            if phase == LOG_PHASE_MS["att"]:
                logs["att"].append([ms, *x[Q]])
            if phase == LOG_PHASE_MS["kin"]:
                logs["kin"].append([ms, *state.position, *state.velocity])
            if phase == 0:
                truth.append(self._truth_row(t, x, aux.tension))

            min_tension = min(min_tension, aux.tension) if self.config.payload else min_tension
            self.x, _ = rk4_step(self.dyn, x, self.omega_cmd, self.dt, ext)

        frames = {name: pd.DataFrame(rows, columns=[TIME_COL] + [v.name for v in BLOCKS[name]])
                  for name, rows in logs.items()}
        meta = {"vbat": vbat, "thrust_scale": self.opt.thrust_scale, "noise": self.opt.noise,
                "seed": self.opt.seed, "total_mass": self.total_mass}
        return SimResult(frames, pd.DataFrame(truth).set_index("t"), float(min_tension),
                         capped, meta)

    def _truth_row(self, t, x, tension) -> dict:
        roll, pitch, yaw = quat_to_euler_rpy(x[Q])
        row = {"t": t, "x": x[P][0], "y": x[P][1], "z": x[P][2],
               "vx": x[V][0], "vy": x[V][1], "vz": x[V][2],
               "roll": roll, "pitch": pitch, "yaw": yaw,
               "setpoint_x": self.setpoint.position[0], "setpoint_y": self.setpoint.position[1],
               "setpoint_z": self.setpoint.position[2]}
        for i in range(4):
            row[f"omega_{i + 1}"] = x[OMEGA][i]
        if self.config.payload is not None:
            th = swing_angles(x[S])
            pp = self.dyn.payload_position(x)
            row.update({"theta_x": th[0], "theta_y": th[1], "tension": tension,
                        "payload_x": pp[0], "payload_y": pp[1], "payload_z": pp[2]})
        return row
