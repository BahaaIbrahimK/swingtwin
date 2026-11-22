"""Identification of one payload flight: mass from the hover window, then cable length, damping and
the reconstructed swing, with uncertainty. Works on any flight stored by ``io_flight``.

Window times in a flight's metadata are protocol times; ``protocol_t0_cf_s`` (0 in simulation,
recorded by the flight script on real drones) maps them onto the Crazyflie clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from twin_core.models.params import ModelConfig

from .mass import MassEstimate, ThrustCalibration, estimate_payload_mass
from .swing import SwingData, SwingEstimate, SwingIdentifier, prepare_swing_data


@dataclass
class IdentificationResult:
    mass: MassEstimate
    swing: SwingEstimate
    length_std_total: float  # m, includes the propagated mass-ratio uncertainty
    reconstruction: pd.DataFrame
    data: SwingData

    def summary(self) -> dict:
        lo, hi = self.length_interval()
        return {
            "payload_mass_g": 1e3 * self.mass.value,
            "payload_mass_std_g": 1e3 * self.mass.std,
            "length_m": self.swing.length,
            "length_std_m": self.length_std_total,
            "length_95_m": [lo, hi],
            "swing_damping_per_s": self.swing.damping,
            "swing_damping_std_per_s": self.swing.damping_std,
            "free_support_frequency_hz": self.swing.natural_frequency / (2 * math.pi),
            "accelerometer_noise_std_g": self.swing.measurement_noise_std / 9.81,
            "innovation_lag1_autocorrelation": self.swing.whiteness_lag1,
            "variance_inflation": self.swing.variance_inflation,
        }

    def length_interval(self, z: float = 1.96):
        s = self.length_std_total / self.swing.length
        return self.swing.length * math.exp(-z * s), self.swing.length * math.exp(z * s)


def shift(windows: list, offset: float) -> list[tuple[float, float]]:
    return [(a + offset, b + offset) for a, b in windows]


def identify_flight(logs: dict, meta: dict, config: ModelConfig,
                    calibration: ThrustCalibration) -> IdentificationResult:
    windows = meta["protocol"]["windows"]
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    (mass_window,) = shift(windows["mass"], t0)
    mass = estimate_payload_mass(logs["mot"], mass_window, config.vehicle, calibration)

    m_q = calibration.vehicle_mass
    mu = mass.value / m_q
    mu_std = mu * math.hypot(mass.std / mass.value, calibration.vehicle_mass_std / m_q)
    drag = {"x": config.vehicle.body_drag[0] / m_q, "y": config.vehicle.body_drag[1] / m_q}
    end = shift(windows["free_swing"], t0)[-1][1]
    data = prepare_swing_data(logs, (mass_window[0], end))
    ident = SwingIdentifier(mu, drag)
    swing = ident.fit(data)
    # at a fixed observed frequency L scales with (1 + mu): propagate the mass uncertainty
    length_std = math.hypot(swing.length_std, swing.length * mu_std / (1.0 + mu))
    return IdentificationResult(mass, swing, length_std, ident.reconstruct(data, swing), data)
