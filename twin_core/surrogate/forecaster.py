"""``SurrogateForecaster``: the decision layer's ``Forecaster`` protocol, served by surrogates.

For a route and a payload belief:
1. sample the belief (mass, length, damping);
2. map every sample and the route to the surrogate inputs of the route's shaper
   (r = route.omega_n / omega_true(sample), omega_true = sqrt(g (1 + m/m_q) / L));
3. predict the noise-free peak swing and delivery time; add the model's own predictive
   uncertainty (GP posterior std; a constant CV error for models without one);
4. optionally add the calibrated sensor-noise term to the peak swing (``noise.NoiseTerm``);
5. delivery times beyond the forecast horizon become ``inf`` (as in ``simulate_outcome``).

Coordination rule of ``decision.metrics`` (Step 6): the **peak swing includes** the sensor noise;
the **delivery time is noise-free** (the ambient noise swing exceeds its 2 deg tolerance), so the
delivery samples carry only the belief sampling and the model's own uncertainty, never the noise
term.

Samples outside the training box are *flagged*, never extrapolated silently: the forecast carries
a per-sample ``out_of_domain`` mask and a warning is issued; ``on_out_of_domain="raise"`` refuses,
``"simulate"`` replaces those samples by exact simulations (slow, needs the model config).

``forecast_many`` forecasts a list of routes with one shared set of belief samples (common random
numbers, a fair comparison between routes) and one batched prediction per shaper: this is the
call the decision layer should use for a whole candidate set.
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.routes import SHAPERS, RouteSpec
from twin_core.decision.simulate import SETTLE_S, simulate_outcome
from twin_core.models.trajectory import smoothstep7

from .dataset import DATA_SETTLE_S
from .domain import VERTICAL_TOL_M, in_domain, inputs_from_route, route_geometry


class OutOfDomainError(ValueError):
    pass


class OutOfDomainWarning(UserWarning):
    pass


@dataclass(frozen=True)
class SurrogateSwingForecast(SwingForecast):
    out_of_domain: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    peak_model_std_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_simulated: int = 0  # samples answered by exact simulation (on_out_of_domain="simulate")

    @property
    def fraction_out_of_domain(self) -> float:
        return float(np.mean(self.out_of_domain)) if len(self.out_of_domain) else 0.0


@lru_cache(maxsize=4096)
def peak_reference_acceleration(route: RouteSpec, samples: int = 4001) -> float:
    """Vectorised ``RouteSpec.peak_acceleration`` (same grid, same value to rounding)."""
    ts = np.linspace(0.0, route.total_duration, samples)
    acc = np.zeros_like(ts)
    for ti, amp in route.impulses:
        acc += amp * smoothstep7((ts - ti) / route.duration)[2]
    return float(np.max(np.abs(acc)) * route.distance / route.duration**2)


@dataclass
class OutputModels:
    peak: object  # predict(X, return_std) -> deg
    delivery: object  # predict(X, return_std) -> s (absolute or after the route, see below)
    delivery_after_route: bool = False  # True: model predicts delivery - route.total_duration


class SurrogateForecaster:
    def __init__(self, models: dict[str, OutputModels], vehicle_mass: float, noise=None,
                 horizon_s: float = SETTLE_S, model_uncertainty: bool = True,
                 on_out_of_domain: str = "flag", config=None, meta: dict | None = None):
        missing = set(SHAPERS) - set(models)
        if missing:
            raise ValueError(f"no surrogate for shaper(s) {sorted(missing)}")
        if horizon_s > DATA_SETTLE_S:
            raise ValueError(f"horizon {horizon_s} s exceeds the {DATA_SETTLE_S} s hold of the "
                             "training data: longer delivery times are censored there")
        if on_out_of_domain not in ("flag", "raise", "simulate"):
            raise ValueError("on_out_of_domain must be 'flag', 'raise' or 'simulate'")
        if on_out_of_domain == "simulate" and config is None:
            raise ValueError("on_out_of_domain='simulate' needs the model config")
        self.models, self.vehicle_mass, self.noise = models, vehicle_mass, noise
        self.horizon_s, self.model_uncertainty = horizon_s, model_uncertainty
        self.on_out_of_domain, self.config = on_out_of_domain, config
        self.meta = meta or {}

    # ------------------------------------------------------------------ protocol
    def forecast(self, route: RouteSpec, belief: PayloadBelief, n_samples: int,
                 rng: np.random.Generator) -> SurrogateSwingForecast:
        return self.forecast_many([route], belief, n_samples, rng)[0]

    def forecast_many(self, routes: list[RouteSpec], belief: PayloadBelief, n_samples: int,
                      rng: np.random.Generator) -> list[SurrogateSwingForecast]:
        samples = belief.sample(n_samples, rng)
        return self.forecast_samples(routes, samples, rng)

    # ------------------------------------------------------------------ core
    def route_inputs(self, route: RouteSpec, samples: np.ndarray):
        """Inputs and the in-domain mask for one route and n samples (mass, length, damping)."""
        X = inputs_from_route(route, samples, self.vehicle_mass)
        ok = in_domain(X, route.shaper)
        if route_geometry(route).vertical > VERTICAL_TOL_M:
            ok[:] = False  # the surrogate only knows level moves
        return X, ok

    def predict(self, shaper: str, X: np.ndarray):
        """Noise-free means and model stds: (peak, peak_std, delivery, delivery_std)."""
        m = self.models[shaper]
        pk, pk_sd = m.peak.predict(X, return_std=True)
        dl, dl_sd = m.delivery.predict(X, return_std=True)
        return np.asarray(pk), np.asarray(pk_sd), np.asarray(dl), np.asarray(dl_sd)

    def forecast_samples(self, routes: list[RouteSpec], samples: np.ndarray,
                         rng: np.random.Generator) -> list[SurrogateSwingForecast]:
        samples = np.atleast_2d(np.asarray(samples, float))
        n = len(samples)
        per_route = [self.route_inputs(r, samples) for r in routes]
        ood_count = sum(int((~ok).sum()) for _, ok in per_route)
        if ood_count and self.on_out_of_domain == "raise":
            raise OutOfDomainError(f"{ood_count} of {n * len(routes)} route samples lie outside "
                                   "the surrogate's training box")
        # one batched prediction per shaper
        preds = [None] * len(routes)
        for shaper in SHAPERS:
            idx = [i for i, r in enumerate(routes) if r.shaper == shaper]
            if not idx:
                continue
            out = self.predict(shaper, np.vstack([per_route[i][0] for i in idx]))
            for j, i in enumerate(idx):
                preds[i] = [a[j * n:(j + 1) * n] for a in out]
        results = []
        for route, (X, ok), (pk, pk_sd, dl, dl_sd) in zip(routes, per_route, preds):
            if self.models[route.shaper].delivery_after_route:
                dl = dl + route.total_duration
            if self.model_uncertainty:
                pk = pk + pk_sd * rng.standard_normal(n)
                dl = dl + dl_sd * rng.standard_normal(n)
            pk, dl = np.maximum(pk, 0.0), np.maximum(dl, 0.0)
            n_sim = 0
            if self.on_out_of_domain == "simulate" and not ok.all():
                bad = np.where(~ok)[0]
                for k in bad:
                    o = simulate_outcome(self.config, route, *samples[k], settle_s=self.horizon_s)
                    pk[k], dl[k] = o.peak_swing_deg, o.delivery_time_s
                n_sim = len(bad)
            if self.noise is not None:
                pk = self.noise.sample(pk, route.total_duration + self.horizon_s, rng,
                                       shaper=route.shaper)
            dl = np.where(dl > route.total_duration + self.horizon_s, np.inf, dl)
            results.append(SurrogateSwingForecast(
                peak_swing_deg=pk, delivery_time_s=dl,
                peak_accel_mps2=peak_reference_acceleration(route),
                out_of_domain=~ok, peak_model_std_deg=pk_sd, n_simulated=n_sim))
        if ood_count and self.on_out_of_domain == "flag":
            warnings.warn(f"{ood_count} of {n * len(routes)} route samples lie outside the "
                          "surrogate's training box; their forecasts are extrapolations "
                          "(see SurrogateSwingForecast.out_of_domain)", OutOfDomainWarning,
                          stacklevel=3)
        return results

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if k != "config"}
        with open(path, "wb") as f:
            pickle.dump(state, f)
        return path

    @classmethod
    def load(cls, path: str | Path, **overrides) -> "SurrogateForecaster":
        """Load a saved forecaster (same scikit-learn version). ``overrides`` replace settings,
        e.g. ``noise=None``, ``horizon_s=...``, ``on_out_of_domain=...``, ``config=...``."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        state.update(overrides)
        return cls(state.pop("models"), state.pop("vehicle_mass"), **state)
