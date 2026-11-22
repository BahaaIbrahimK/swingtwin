"""Execute a decided route on the full virtual Crazyflie, through the return arrow.

``simulate_outcome`` (the forecast model) feeds the route reference straight into the PID
cascade. Here the route goes the way it would go to the real drone: its Poly4D pieces are written
into the HL commander's 4096-byte trajectory memory (24-byte memory packets, float32), defined,
and started with ``start_trajectory``; the firmware replica (planner, HL commander, supervisor,
stabilizer) then flies it on the hybrid taut/slack cable model. Scores use ``metrics`` exactly as
the forecaster does, so forecast and realisation are comparable.

The flight starts in steady hover at the route start (``CrazyflieSim.reset_hover``), uploads the
route during the hover (on hardware the upload takes ~0.5 s of radio packets, before the start
command), holds for ``lead_s``, then starts the trajectory in absolute coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

from twin_core.models.params import ModelConfig
from twin_core.sensors.models import SensorNoise
from twin_core.sim.crazyflie import CrazyflieSim
from twin_core.sim.simulator import SimOptions

from .metrics import delivery_time, peak_swing_deg
from .routes import RouteSpec
from .simulate import LEAD_S, SETTLE_S, RouteOutcome, pivot_damping_from_rate

TRUTH_EVERY_TICKS = 10  # 100 Hz, the same sampling as FlightSimulator's truth table


@dataclass
class ExecutedRoute:
    outcome: RouteOutcome
    truth: pd.DataFrame  # CrazyflieSim truth rows at 100 Hz, indexed by t (s)
    upload_ok: bool
    start_result: int  # return code of start_trajectory (0 = accepted)
    t_start: float  # simulator time of the start command (s)
    commands: list  # the simulator's command log (memory writes, define, start)


def fly_route_in_crazyflie(config: ModelConfig, route: RouteSpec, mass: float, length: float,
                           damping_rate: float = 0.0, noise: SensorNoise | None = None,
                           seed: int = 0, lead_s: float = LEAD_S, settle_s: float = SETTLE_S,
                           trajectory_id: int = 1, start_addr: int = 0,
                           thrust_scale: float = 1.0) -> ExecutedRoute:
    """Fly ``route`` with a payload (mass kg, cable length m, swing damping rate 1/s) through
    the uploaded-trajectory path of the firmware replica, and score it."""
    payload = replace(config.payload, mass=mass, cable_length=length,
                      pivot_damping=pivot_damping_from_rate(damping_rate, mass, length))
    sim = CrazyflieSim(config.with_payload(payload),
                       SimOptions(noise=noise or SensorNoise(), seed=seed,
                                  thrust_scale=thrust_scale))
    sim.reset_hover(position=route.start)
    rows, capped = [], [0]

    def listen(s):
        if s.out is not None and s.out.capped:
            capped[0] += 1
        if s.tick % TRUTH_EVERY_TICKS == 0:
            rows.append(s.truth_row())

    sim.listeners.append(listen)
    pieces = route.poly4d_pieces()
    upload_ok = sim.upload_trajectory(pieces, start_addr)
    define = sim.define_trajectory(trajectory_id, start_addr, len(pieces))
    if not upload_ok or define != 0:
        raise RuntimeError(f"route upload failed (upload ok={upload_ok}, define={define})")
    sim.run(lead_s)
    t_start = sim.t
    started = sim.start_trajectory(trajectory_id, 1.0)
    sim.run(route.total_duration + settle_s)
    truth = pd.DataFrame(rows).set_index("t")
    after = truth[truth.index >= t_start]
    outcome = RouteOutcome(
        peak_swing_deg=peak_swing_deg(truth, t0=t_start),
        delivery_time_s=delivery_time(truth, route.goal[:2], t_start=t_start),
        min_tension_n=float(after["tension"].min()) if len(after) else math.nan,
        capped_ticks=int(capped[0]),
    )
    return ExecutedRoute(outcome, truth, upload_ok, started, t_start, list(sim.command_log))
