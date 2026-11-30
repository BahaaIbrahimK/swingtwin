"""Surrogate of the laboratory round trip (GOALS.md, step 4).

The decision for the lab task needs, for every candidate trip and every belief sample, the swing
the trip itself adds (noise-free closed-loop peak from the trip start to 2 s after it ends) and the
time until the bead has settled back home. The exact answer is a closed-loop simulation of the
updated C1 model (``lab.c1_config``); this module learns it with one Gaussian process per shaper
and per output (``models.GpSurrogate``, Matern 5/2, ARD), so a decision is screened in about a
second and only the chosen trip is confirmed by simulation (``decide(confirm_forecaster=...)``).

Inputs (physical units; the trip starts at (0, 0, 1.5 m), out along +x, hold 2 s, back):

=================  ==============  ===============================================================
name               range           meaning
=================  ==============  ===============================================================
mass_kg            [0.003, 0.012]  payload mass (the 4 g and 9 g beads, the thrust limit ~11.7 g)
length_m           [0.12, 0.30]    effective string length
damping_per_s      [0.0, 1.5]      swing damping rate of the twin (real identifications 0.45-1.07)
distance_m         [0.4, 1.0]      distance to B (lab default 0.75 m; safety zone 1.2 m)
leg_time_s         [0.75, 4.0]     duration of each leg's go_to move
freq_ratio         [0.85, 1.15]    shaper design frequency / free-support frequency (shaped only)
design_zeta        [0.0, 0.2]      damping ratio of the shaper design (closed-loop 0.06-0.15)
=================  ==============  ===============================================================

Outputs: ``added_peak_deg`` (noise-free) and ``back_home_s`` (``metrics.delivery_time`` with
goal = start). Samples outside the box are flagged (``out_of_domain``) and the decision layer
forecasts that candidate with its exact fallback instead.
"""

from __future__ import annotations

import math
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.kinematics import peak_acceleration
from twin_core.decision.routes import SHAPERS, RoundTripSpec
from twin_core.models.params import GRAVITY

BOUNDS = {"mass_kg": (0.003, 0.012), "length_m": (0.12, 0.30), "damping_per_s": (0.0, 1.5),
          "distance_m": (0.4, 1.0), "leg_time_s": (0.75, 4.0), "freq_ratio": (0.85, 1.15),
          "design_zeta": (0.0, 0.2)}
PLAIN = ("mass_kg", "length_m", "damping_per_s", "distance_m", "leg_time_s")
SHAPED = PLAIN + ("freq_ratio", "design_zeta")
OUTPUTS = ("added_peak_deg", "back_home_s")
HEIGHT_M = 1.5
HOLD_S = 2.0
WINDOW_S = 2.0  # peak from the trip start to 2 s after it ends (as SimulationForecaster)
SETTLE_S = 6.0
LEAD_S = 0.5


def input_names(shaper: str) -> tuple[str, ...]:
    if shaper not in SHAPERS:
        raise ValueError(f"unknown shaper {shaper!r}")
    return PLAIN if shaper == "none" else SHAPED


def omega_free(mass, length, vehicle_mass: float):
    return np.sqrt(GRAVITY * (1.0 + np.asarray(mass) / vehicle_mass) / np.asarray(length))


def route_from_inputs(shaper: str, x, vehicle_mass: float) -> RoundTripSpec:
    v = dict(zip(input_names(shaper), np.asarray(x, float)))
    start, via = (0.0, 0.0, HEIGHT_M), (v["distance_m"], 0.0, HEIGHT_M)
    if shaper == "none":
        return RoundTripSpec(start, via, v["leg_time_s"], hold_s=HOLD_S)
    w = float(omega_free(v["mass_kg"], v["length_m"], vehicle_mass))
    return RoundTripSpec(start, via, v["leg_time_s"], shaper, v["freq_ratio"] * w,
                         v["design_zeta"], hold_s=HOLD_S)


def inputs_from_route(route: RoundTripSpec, samples: np.ndarray, vehicle_mass: float):
    s = np.atleast_2d(np.asarray(samples, float))
    m, L, b = s[:, 0], s[:, 1], s[:, 2]
    n = len(s)
    cols = [m, L, b, np.full(n, route.distance), np.full(n, route.duration)]
    if route.shaper != "none":
        cols += [route.omega_n / omega_free(m, L, vehicle_mass), np.full(n, route.zeta)]
    return np.column_stack(cols)


def in_domain(X: np.ndarray, shaper: str) -> np.ndarray:
    names = input_names(shaper)
    lo = np.array([BOUNDS[k][0] for k in names])
    hi = np.array([BOUNDS[k][1] for k in names])
    pad = 1e-9 * (hi - lo)
    return np.all((X >= lo - pad) & (X <= hi + pad), axis=1)


# ------------------------------------------------------------------ data
def run_case(case: dict) -> dict:
    """One training case on the updated C1 model (noise-free)."""
    from twin_core import lab
    from twin_core.decision.metrics import peak_swing_deg
    from twin_core.decision.simulate import simulate_outcome

    config = lab.c1_config()
    shaper = case["shaper"]
    x = [case[k] for k in input_names(shaper)]
    route = route_from_inputs(shaper, x, config.vehicle.mass)
    t0 = time.perf_counter()
    out, res = simulate_outcome(config, route, case["mass_kg"], case["length_m"],
                                case["damping_per_s"], lead_s=LEAD_S, settle_s=SETTLE_S,
                                return_result=True)
    peak = peak_swing_deg(res.truth, t0=LEAD_S, t1=LEAD_S + route.total_duration + WINDOW_S)
    return {**case, "added_peak_deg": peak, "back_home_s": out.delivery_time_s,
            "trip_s": route.total_duration, "peak_accel_mps2": peak_acceleration(route),
            "min_tension_n": out.min_tension_n, "wall_s": time.perf_counter() - t0}


def design(n_plain: int, n_shaped: int, seed: int = 2026) -> list[dict]:
    """Latin hypercube designs per shaper (scrambled, seeded)."""
    from scipy.stats import qmc

    cases = []
    for shaper, n in (("none", n_plain), ("zv", n_shaped), ("zvd", n_shaped)):
        names = input_names(shaper)
        lo = np.array([BOUNDS[k][0] for k in names])
        hi = np.array([BOUNDS[k][1] for k in names])
        X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(n), lo, hi)
        cases += [{"case_id": f"rt-{shaper}-{i:04d}", "shaper": shaper,
                   **{k: float(v) for k, v in zip(names, x)}} for i, x in enumerate(X)]
    return cases


def generate(cases: list[dict], out_path: Path, workers: int = 4, log=print) -> pd.DataFrame:
    """Run the cases not yet in ``out_path`` (resumable checkpoints every 25 cases)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(out_path).to_dict("records") if out_path.exists() else []
    done = {r["case_id"] for r in rows}
    todo = [c for c in cases if c["case_id"] not in done]
    log(f"{out_path.name}: {len(done)} done, {len(todo)} to run")
    t = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_case, c) for c in todo]
            for k, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if k % 25 == 0 or k == len(todo):
                    pd.DataFrame(rows).to_parquet(out_path, index=False)
                    log(f"  {k}/{len(todo)}  {(time.perf_counter() - t) / 60:.1f} min")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ model
@dataclass
class RoundTripSurrogate:
    """One GP per shaper and output; trained on noise-free simulations of the C1 model."""

    vehicle_mass: float
    models: dict = field(default_factory=dict)  # (shaper, output) -> fitted model
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame, vehicle_mass: float, n_restarts: int = 2,
            seed: int = 0) -> "RoundTripSurrogate":
        from .models import GpSurrogate, LogTarget

        s = cls(vehicle_mass)
        for shaper in SHAPERS:
            d = df[(df.shaper == shaper) & np.isfinite(df.back_home_s)]
            X = d[list(input_names(shaper))].to_numpy()
            s.models[(shaper, "added_peak_deg")] = LogTarget(
                GpSurrogate(n_restarts=n_restarts, seed=seed)).fit(X, d.added_peak_deg.to_numpy())
            s.models[(shaper, "back_home_s")] = GpSurrogate(
                n_restarts=n_restarts, seed=seed).fit(X, d.back_home_s.to_numpy())
            s.meta[shaper] = {"n_train": int(len(d)),
                              "censored_dropped": int(((df.shaper == shaper)
                                                       & ~np.isfinite(df.back_home_s)).sum())}
        return s

    def predict(self, shaper: str, X: np.ndarray):
        pk, pk_sd = self.models[(shaper, "added_peak_deg")].predict(X, return_std=True)
        bh, bh_sd = self.models[(shaper, "back_home_s")].predict(X, return_std=True)
        return np.asarray(pk), np.asarray(pk_sd), np.asarray(bh), np.asarray(bh_sd)

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "RoundTripSurrogate":
        return pickle.loads(Path(path).read_bytes())


@dataclass(frozen=True)
class RoundTripForecast(SwingForecast):
    out_of_domain: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


class RoundTripSurrogateForecaster:
    """The decision layer's ``Forecaster`` for round trips, served by the surrogate: the belief
    samples' added peak and back-home time, with the GP's own predictive uncertainty drawn per
    sample (common random numbers: the samples and the draws come from ``rng`` in a fixed order).
    """

    def __init__(self, surrogate: RoundTripSurrogate):
        self.s = surrogate
        self.calls = 0

    def forecast(self, route, belief: PayloadBelief, n_samples: int,
                 rng: np.random.Generator) -> RoundTripForecast:
        if getattr(route, "kind", "one_way") != "round_trip" or \
                abs(route.hold_s - HOLD_S) > 1e-9 or abs(route.start[2] - HEIGHT_M) > 0.05:
            raise ValueError("the round-trip surrogate covers 2 s holds at 1.5 m only")
        self.calls += 1
        samples = belief.sample(n_samples, rng)
        z = rng.standard_normal((2, n_samples))
        X = inputs_from_route(route, samples, self.s.vehicle_mass)
        ok = in_domain(X, route.shaper)
        pk, pk_sd, bh, bh_sd = self.s.predict(route.shaper, np.clip(
            X, [BOUNDS[k][0] for k in input_names(route.shaper)],
            [BOUNDS[k][1] for k in input_names(route.shaper)]))
        peaks = np.maximum(pk + pk_sd * z[0], 0.0)
        home = np.maximum(bh + bh_sd * z[1], route.total_duration)
        return RoundTripForecast(peaks, home, peak_acceleration(route), out_of_domain=~ok)
