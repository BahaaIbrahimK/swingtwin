"""Payload mass from the logged rotor speeds in a hover window.

In a steady hover the rotors carry the whole weight:  sum_i F(omega_i) = (m_q + m_p) (g + a_z).
F is the vehicle's thrust curve (config). Its absolute scale is the weakest link (a 5 % curve
error is ~3 g of payload), so each drone is calibrated once by hovering *without* payload at a
weighed mass m_q. With F0 the calibration-hover thrust and Fp the payload-hover thrust:

    m_p = m_q * (r - 1),     r = (Fp / F0) * (g + a_z,0) / (g + a_z,p)

so any common scale error of the curve cancels. Uncertainty is propagated through r and m_q.

Rotor speeds inside a window are strongly autocorrelated (the altitude loop wanders slowly), so
the uncertainty of each window mean comes from a moving-block bootstrap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from twin_core.models.params import GRAVITY, VehicleParams
from twin_core.sensors.log_schema import to_si

RPM_COLS = ["omega_1", "omega_2", "omega_3", "omega_4"]


@dataclass(frozen=True)
class MassEstimate:
    value: float  # kg
    std: float  # kg, 1-sigma
    n_samples: int
    method: str

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        return self.value - z * self.std, self.value + z * self.std

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ThrustCalibration:
    """No-payload hover of one drone at a weighed mass (the drone's individualisation)."""

    thrust_mean: float  # N, mean of sum F(omega) in the calibration window
    thrust_mean_std: float  # N
    vehicle_mass: float  # kg, weighed
    vehicle_mass_std: float  # kg, scale uncertainty
    g_eff: float = GRAVITY

    @property
    def kappa(self) -> float:
        """Scale of the thrust curve for this drone (1 = curve exactly right)."""
        return self.vehicle_mass * self.g_eff / self.thrust_mean

    def to_dict(self) -> dict:
        return {**asdict(self), "kappa": self.kappa}


def window_total_thrust(mot_raw: pd.DataFrame, window: tuple[float, float],
                        vehicle: VehicleParams) -> np.ndarray:
    """Per-sample sum of rotor thrusts (N) inside [t0, t1) of the Crazyflie clock (s)."""
    si = to_si("mot", mot_raw)
    t = si.index.to_numpy()
    sel = (t >= window[0]) & (t < window[1])
    omega = si.loc[sel, RPM_COLS].dropna().to_numpy()  # invalid (65535) samples are dropped
    if len(omega) == 0:
        raise ValueError(f"no valid rotor-speed samples in window {window}")
    return vehicle.rotor_thrust(omega).sum(axis=1)


def block_bootstrap_mean_std(x: np.ndarray, block: int, n_boot: int = 2000,
                             rng: np.random.Generator | None = None) -> float:
    """Std of the sample mean of an autocorrelated series by the moving-block bootstrap."""
    rng = rng or np.random.default_rng(0)
    n = len(x)
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return float(x[idx].mean(axis=1).std(ddof=1))


def calibrate_thrust(mot_raw, window, vehicle: VehicleParams, vehicle_mass: float,
                     vehicle_mass_std: float = 1e-5, vertical_accel: float = 0.0,
                     block: int = 100) -> ThrustCalibration:
    f = window_total_thrust(mot_raw, window, vehicle)
    return ThrustCalibration(float(f.mean()), block_bootstrap_mean_std(f, block),
                             vehicle_mass, vehicle_mass_std, GRAVITY + vertical_accel)


def estimate_payload_mass(mot_raw, window, vehicle: VehicleParams,
                          calibration: ThrustCalibration | None = None,
                          vertical_accel: float = 0.0, block: int = 100) -> MassEstimate:
    """Payload mass with 1-sigma uncertainty.

    With a calibration: the ratio method above. Without: the absolute method
    m_p = mean(sum F) / (g + a_z) - m_q(config), whose curve-scale error is NOT included."""
    f = window_total_thrust(mot_raw, window, vehicle)
    g_eff = GRAVITY + vertical_accel
    fp, fp_std = float(f.mean()), block_bootstrap_mean_std(f, block)
    if calibration is None:
        total = fp / g_eff
        return MassEstimate(total - vehicle.mass, total * fp_std / fp, len(f), "absolute")
    c = calibration
    r = (fp / c.thrust_mean) * (c.g_eff / g_eff)
    r_std = r * np.hypot(fp_std / fp, c.thrust_mean_std / c.thrust_mean)
    value = c.vehicle_mass * (r - 1.0)
    std = np.hypot((r - 1.0) * c.vehicle_mass_std, c.vehicle_mass * r_std)
    return MassEstimate(float(value), float(std), len(f), "calibrated ratio")
