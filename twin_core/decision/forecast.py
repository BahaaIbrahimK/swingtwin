"""The exact (slow) forecaster: fly every belief sample on the closed-loop model.

For each of ``n_samples`` draws (m_p, L, b) from the twin's ``PayloadBelief``:

* **swing** run: ``simulate_outcome`` with the sensor noise (``noise``) and its own noise seed.
  The bead swings ~3-5 deg in hover from position-estimate noise alone (Step 3), so the swing
  limit is only meaningful with the noise. The run starts ``lead_s`` before the route (3 s
  by default with noise, so the noise-driven swing is already developed when the move starts)
  and the peak is taken from the route start to ``swing_window_s`` after the reference stops.
* **delivery** run: the same sample without noise, scored with the proposal's delivery time
  (payload within 10 cm and 2 deg from then on). Under the assumed noise that tolerance is not
  reachable even in hover, so delivery is a property of the route and payload, forecast
  noise-free. ``delivery_samples`` limits how many samples get this run (default: all).

Common random numbers: the samples and the noise seeds are drawn from ``rng`` in a fixed order,
so two routes forecast with generators seeded alike see the same payloads and the same noise.
Runs go to a process pool (``workers``, default 4: the CPU is shared); ``workers=0`` runs them
in this process.

Optional early rejection (``early_stop=(limit_deg, max_exceed_fraction)``): the noisy runs go in
batches of ``batch`` and stop as soon as the number of peaks above ``limit_deg`` exceeds
floor(max_exceed_fraction x n_samples). The route is then certainly inadmissible for that
decision rule (the samples are a fixed prefix of the same common random numbers), so the
admissibility decision is exactly the one of the full forecast; the returned forecast holds the
samples flown so far (``stopped_early``) and no delivery runs (delivery = inf).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass

import numpy as np

from twin_core.models.params import ModelConfig
from twin_core.sensors.models import SensorNoise

from .api import PayloadBelief, SwingForecast
from .kinematics import peak_acceleration
from .metrics import peak_swing_deg
from .routes import RouteSpec
from .simulate import LEAD_S, SETTLE_S, simulate_outcome

NOISY_LEAD_S = 3.0
SWING_WINDOW_S = 2.0
RESIDUAL_DELAY_S = 0.5  # residual swing is measured from this long after the reference stops


@dataclass(frozen=True)
class SimulationForecast(SwingForecast):
    """``SwingForecast`` plus what the simulator also knows (optional for other forecasters)."""

    nominal_peak_swing_deg: np.ndarray | None = None  # noise-free peaks of the delivery samples
    residual_swing_deg: np.ndarray | None = None  # noise-free, 0.5 s after the reference stops
                                                  # until the end of the swing window
    min_tension_n: float = math.nan
    saturated_fraction: float = 0.0  # share of runs in which the thrust cap acted
    samples: np.ndarray | None = None  # n x 3 (mass kg, length m, damping 1/s)
    seeds: np.ndarray | None = None
    stopped_early: bool = False  # early rejection: only a prefix of the noisy runs was flown
    release_swing_deg: np.ndarray | None = None  # round trip: peak swing during the hold at B
                                                 # (same runs as peak_swing_deg)


def _is_noise_free(noise: SensorNoise | None) -> bool:
    return noise is None or noise == SensorNoise()


def _run(args):
    """One closed-loop run, scored in the worker (only numbers cross the process boundary)."""
    config, route, m, L, b, noise, seed, lead, settle, window, thrust_scale, turb_q = args
    out, res = simulate_outcome(config, route, m, L, b, noise=noise, seed=seed, lead_s=lead,
                                settle_s=settle, thrust_scale=thrust_scale, return_result=True,
                                payload_turbulence_q=turb_q)
    t_stop = lead + route.total_duration
    peak = peak_swing_deg(res.truth, t0=lead, t1=t_stop + window)
    residual = (peak_swing_deg(res.truth, t0=t_stop + RESIDUAL_DELAY_S, t1=t_stop + window)
                if window > RESIDUAL_DELAY_S + 0.01 else math.nan)
    w = getattr(route, "release_window", None)  # round trip: the hold at B
    release = (peak_swing_deg(res.truth, t0=lead + w[0], t1=lead + w[1]) if w is not None
               else math.nan)
    return peak, residual, out.delivery_time_s, out.min_tension_n, out.capped_ticks, release


class SimulationForecaster:
    def __init__(self, config: ModelConfig, noise: SensorNoise | None = None,
                 workers: int | None = 4, lead_s: float | None = None,
                 swing_window_s: float = SWING_WINDOW_S, settle_s: float = SETTLE_S,
                 delivery_samples: int | None = None, thrust_scale: float = 1.0,
                 early_stop: tuple[float, float] | None = None, batch: int = 12,
                 payload_turbulence_q: float = 0.0):
        # payload_turbulence_q: rotor-wake forcing of the bead (SimOptions), applied in the noisy
        # runs only, like the sensor noise; the noise-free delivery runs stay deterministic
        self.payload_turbulence_q = float(payload_turbulence_q)
        self.early_stop = early_stop
        self.batch = int(batch)
        self.config = config
        self.noise = None if _is_noise_free(noise) else noise
        self.workers = min(workers if workers is not None else 4, os.cpu_count() or 1)
        self.lead_s = lead_s if lead_s is not None else (LEAD_S if self.noise is None
                                                         else NOISY_LEAD_S)
        self.swing_window_s = swing_window_s
        self.settle_s = settle_s
        self.delivery_samples = delivery_samples
        self.thrust_scale = thrust_scale
        self._pool = None
        self.runs = 0  # closed-loop runs flown so far (cost bookkeeping)

    # ------------------------------------------------------------------ pool
    def _map(self, jobs):
        self.runs += len(jobs)
        if self.workers <= 1:
            return [_run(j) for j in jobs]
        for attempt in range(2):  # every run is seeded, so a retry gives identical results
            if self._pool is None:
                self._pool = ProcessPoolExecutor(max_workers=self.workers)
            try:
                return list(self._pool.map(_run, jobs, chunksize=1))
            except BrokenProcessPool:  # a worker died (e.g. WinError 6 at spawn under load)
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None
                if attempt:
                    raise

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ forecast
    def forecast(self, route: RouteSpec, belief: PayloadBelief, n_samples: int,
                 rng: np.random.Generator) -> SimulationForecast:
        plan = self._plan(route, belief, n_samples, rng)
        if self.noise is None or self.early_stop is None:
            return self._assemble(plan, self._map(plan["jobs"]))
        limit, frac = self.early_stop
        allowed = math.floor(frac * n_samples + 1e-9)
        clean = plan["jobs"][:plan["n_clean"]]
        noisy = plan["jobs"][plan["n_clean"]:]
        done = []
        while len(done) < len(noisy):
            done += self._map(noisy[len(done):len(done) + self.batch])
            if sum(r[0] > limit for r in done) > allowed:
                return self._partial(plan, done)
        return self._assemble(plan, self._map(clean) + done)

    def _partial(self, plan: dict, noisy_results: list) -> SimulationForecast:
        n = len(noisy_results)
        return SimulationForecast(
            peak_swing_deg=np.array([r[0] for r in noisy_results]),
            delivery_time_s=np.array([math.inf]),
            peak_accel_mps2=peak_acceleration(plan["route"]),
            min_tension_n=float(min(r[3] for r in noisy_results)),
            saturated_fraction=float(np.mean([r[4] > 0 for r in noisy_results])),
            samples=plan["samples"][:n], seeds=plan["seeds"][:n], stopped_early=True)

    def forecast_many(self, routes, belief: PayloadBelief, n_samples: int,
                      seed: int = 0) -> list[SimulationForecast]:
        """Forecast several routes in one batch (one pool map, so the workers stay busy), each
        with ``np.random.default_rng(seed)``: common random numbers, as ``decide`` uses."""
        plans = [self._plan(r, belief, n_samples, np.random.default_rng(seed)) for r in routes]
        results = self._map([j for p in plans for j in p["jobs"]])
        out, k = [], 0
        for p in plans:
            out.append(self._assemble(p, results[k:k + len(p["jobs"])]))
            k += len(p["jobs"])
        return out

    def _plan(self, route, belief, n_samples, rng) -> dict:
        samples = belief.sample(n_samples, rng)
        seeds = rng.integers(0, 2**31 - 1, size=n_samples)
        n_del = n_samples if self.delivery_samples is None else min(self.delivery_samples,
                                                                    n_samples)
        cfg, ts, win = self.config, self.thrust_scale, self.swing_window_s
        tq = self.payload_turbulence_q
        clean = [(cfg, route, *map(float, samples[i]), None, 0, LEAD_S, self.settle_s, win, ts,
                  0.0) for i in range(n_samples if self.noise is None else n_del)]
        noisy = [] if self.noise is None else [
            (cfg, route, *map(float, samples[i]), self.noise, int(seeds[i]), self.lead_s, win,
             win, ts, tq) for i in range(n_samples)]
        return {"route": route, "samples": samples, "seeds": seeds, "n_del": n_del,
                "n_clean": len(clean), "jobs": clean + noisy}

    def _assemble(self, plan: dict, results: list) -> SimulationForecast:
        n_clean, n_del = plan["n_clean"], plan["n_del"]
        clean_r, noisy_r = results[:n_clean], results[n_clean:]
        swing_r = clean_r if self.noise is None else noisy_r
        return SimulationForecast(
            peak_swing_deg=np.array([r[0] for r in swing_r]),
            delivery_time_s=np.array([r[2] for r in clean_r[:n_del]]),
            peak_accel_mps2=peak_acceleration(plan["route"]),
            nominal_peak_swing_deg=np.array([r[0] for r in clean_r[:n_del]]),
            residual_swing_deg=np.array([r[1] for r in clean_r[:n_del]]),
            min_tension_n=float(min(r[3] for r in results)),
            saturated_fraction=float(np.mean([r[4] > 0 for r in results])),
            samples=plan["samples"], seeds=plan["seeds"],
            release_swing_deg=(np.array([r[5] for r in swing_r])
                               if getattr(plan["route"], "release_window", None) else None))
