"""Fly one route for one payload hypothesis and score it: the shared ground truth for the
simulation forecaster, the surrogate's training data and the trade study.

The drone starts in steady hover at the route start (``FlightSimulator``, firmware PID cascade),
holds for ``lead_s``, flies the route reference, then holds at the goal for ``settle_s``.
Scores follow ``metrics`` (peak swing from the route start; delivery time from the route start).

The twin's damping is a rate ``b`` (1/s) in the swing model; the simulator's payload uses a pivot
damping torque coefficient ``c`` (N m s). For the moving-pivot pendulum, c = b m_p L^2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from twin_core.models.params import ModelConfig
from twin_core.sensors.models import SensorNoise
from twin_core.sim.simulator import FlightSimulator, SimOptions

from .metrics import delivery_time, peak_swing_deg
from .routes import RouteSpec

LEAD_S = 0.5
SETTLE_S = 6.0


def pivot_damping_from_rate(b: float, mass: float, length: float) -> float:
    return b * mass * length**2


@dataclass(frozen=True)
class RouteOutcome:
    peak_swing_deg: float
    delivery_time_s: float  # inf if the payload has not settled by the end of the settle hold
    min_tension_n: float
    capped_ticks: int


def simulate_outcome(config: ModelConfig, route: RouteSpec, mass: float, length: float,
                     damping_rate: float = 0.0, noise: SensorNoise | None = None, seed: int = 0,
                     lead_s: float = LEAD_S, settle_s: float = SETTLE_S,
                     thrust_scale: float = 1.0, return_result: bool = False,
                     payload_turbulence_q: float = 0.0):
    payload = replace(config.payload, mass=mass, cable_length=length,
                      pivot_damping=pivot_damping_from_rate(damping_rate, mass, length))
    sim = FlightSimulator(config.with_payload(payload),
                          SimOptions(noise=noise or SensorNoise(), seed=seed, thrust_scale=thrust_scale,
                                     payload_turbulence_q=payload_turbulence_q))
    sim.reset(position=route.start)
    res = sim.run(route.as_reference(t0=lead_s), lead_s + route.total_duration + settle_s)
    outcome = RouteOutcome(
        peak_swing_deg=peak_swing_deg(res.truth, t0=lead_s),
        delivery_time_s=delivery_time(res.truth, route.goal[:2], t_start=lead_s),
        min_tension_n=res.min_tension,
        capped_ticks=res.capped_ticks,
    )
    return (outcome, res) if return_result else outcome
