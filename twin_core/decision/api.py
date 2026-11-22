"""The interface between the twin's belief, the forecasters and the decision.

* ``PayloadBelief``: what the twin believes about the payload (from ``identify_flight``), as
  means and 1-sigma uncertainties. Forecasters sample from it.
* ``SwingForecast``: samples of the outcome of one route under that belief.
* ``Forecaster``: anything that turns (route, belief) into a forecast, either a simulator (exact,
  slow) or a surrogate (fast). The decision layer only depends on this protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .routes import RouteSpec


@dataclass(frozen=True)
class PayloadBelief:
    mass: float  # kg
    mass_std: float
    length: float  # m, effective cable length
    length_std: float
    damping: float = 0.0  # 1/s, swing damping rate b of SwingModel
    damping_std: float = 0.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n x 3 samples of (mass, length, damping), truncated to physical values."""
        m = rng.normal(self.mass, self.mass_std, n)
        L = rng.normal(self.length, self.length_std, n)
        b = rng.normal(self.damping, self.damping_std, n)
        return np.column_stack([np.clip(m, 1e-4, None), np.clip(L, 0.02, None),
                                np.clip(b, 0.0, None)])

    @classmethod
    def from_identification(cls, summary: dict) -> "PayloadBelief":
        """Build from ``IdentificationResult.summary()`` (or identification.json)."""
        return cls(mass=summary["payload_mass_g"] / 1e3, mass_std=summary["payload_mass_std_g"] / 1e3,
                   length=summary["length_m"], length_std=summary["length_std_m"],
                   damping=summary.get("swing_damping_per_s", 0.0),
                   damping_std=summary.get("swing_damping_std_per_s", 0.0))


@dataclass(frozen=True)
class SwingForecast:
    peak_swing_deg: np.ndarray  # one value per belief sample
    delivery_time_s: np.ndarray  # inf where the payload did not settle in the forecast horizon
    peak_accel_mps2: float  # of the commanded reference (deterministic)

    def p_exceed(self, swing_limit_deg: float) -> float:
        return float(np.mean(self.peak_swing_deg > swing_limit_deg))

    def swing_quantile(self, q: float) -> float:
        return float(np.quantile(self.peak_swing_deg, q))

    def delivery_quantile(self, q: float) -> float:
        d = np.asarray(self.delivery_time_s, dtype=float)
        return float(np.quantile(d, q)) if np.all(np.isfinite(d)) else math.inf


@runtime_checkable
class Forecaster(Protocol):
    def forecast(self, route: RouteSpec, belief: PayloadBelief, n_samples: int,
                 rng: np.random.Generator) -> SwingForecast: ...
