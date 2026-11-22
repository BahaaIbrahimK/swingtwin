"""How sensor noise enters the swing forecast.

Position-estimate noise (Loco/EKF) makes the controller chase a noisy setpoint error, which keeps
the bead swinging +-5 deg even in hover (Step 3 finding). The surrogate predicts the noise-free
peak p0; a noise term maps it to the noisy peak over the forecast window. Three candidates are
calibrated on paired simulations (the same route flown noise-free and with noise), and the one
with the best CRPS on held-out paired runs is deployed (experiments/surrogate_study.py):

* ``QuantileNoise``: the conditional quantiles of the noisy peak given p0 (and optionally the
  shaper), piecewise linear in p0 (linear quantile regression); no structural assumption;
* ``NoiseTerm``: p = max(|p0 + delta|, M), delta ~ N(mu_d, sigma_d^2) the noise added at the
  deterministic peak, log M ~ N(a + c log(W / 8 s), s_M^2) the largest noise-only swing in the
  window W (the noise-driven swing is the difference of the paired swing histories);
* ``AdditiveNoise``: p = p0 + N(mu, sigma^2), the baseline.

Delivery time is *not* given a noise term (coordination rule in ``decision.metrics``): its 2 deg
tolerance is below the ambient noise swing, so with this noise level the payload never
"delivers" by that definition (82 % of the noisy calibration runs); the surrogate forecasts the
noise-free delivery time.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from twin_core.decision.metrics import peak_swing_deg, total_swing_deg
from twin_core.decision.simulate import LEAD_S, simulate_outcome
from twin_core.models.params import ModelConfig
from twin_core.sensors.models import NOISE_PRESETS

from . import dataset
from .domain import input_names, route_from_inputs

W_REF_S = 8.0


# ----------------------------------------------------------------------------- calibration runs
def run_noise_point(case: dict, config: ModelConfig | None = None) -> list[dict]:
    """Fly one design point noise-free and with ``case['seeds']`` noise seeds; one row per seed."""
    config = config or dataset._CONFIG
    shaper = case["shaper"]
    route = route_from_inputs(shaper, [case[n] for n in input_names(shaper)], config.vehicle.mass)
    m, L, b, settle = case["mass_kg"], case["length_m"], case["damping_per_s"], case["settle_s"]
    t0 = time.perf_counter()
    clean, rc = simulate_outcome(config, route, m, L, b, settle_s=settle, return_result=True)
    wall_clean = time.perf_counter() - t0
    tc = rc.truth.index.to_numpy()
    sel = tc >= LEAD_S
    p0 = peak_swing_deg(rc.truth, t0=LEAD_S)
    i_peak = int(np.argmax(total_swing_deg(rc.truth)[sel]))
    sign = 1.0 if rc.truth["theta_x"].to_numpy()[sel][i_peak] >= 0 else -1.0
    rows = []
    for seed in case["seeds"]:
        t0 = time.perf_counter()
        noisy, rn = simulate_outcome(config, route, m, L, b, noise=NOISE_PRESETS[case["noise"]],
                                     seed=int(seed), settle_s=settle, return_result=True)
        wall = time.perf_counter() - t0
        nx = np.degrees(rn.truth["theta_x"].to_numpy() - rc.truth["theta_x"].to_numpy())[sel]
        ny = np.degrees(rn.truth["theta_y"].to_numpy() - rc.truth["theta_y"].to_numpy())[sel]
        n_mag = np.hypot(nx, ny)
        rows.append({
            **{k: v for k, v in case.items() if k != "seeds"}, "seed": int(seed),
            "p0_deg": p0, "p_noisy_deg": noisy.peak_swing_deg,
            "delta_deg": noisy.peak_swing_deg - p0,
            "noise_at_peak_deg": float(sign * nx[i_peak]),  # adds to |theta| at the peak
            "noise_max_deg": float(n_mag.max()), "noise_rms_x_deg": float(np.sqrt(np.mean(nx**2))),
            "noise_rms_y_deg": float(np.sqrt(np.mean(ny**2))),
            "window_s": float(tc[-1] - LEAD_S), "total_duration_s": route.total_duration,
            "delivery_clean_s": clean.delivery_time_s, "delivery_noisy_s": noisy.delivery_time_s,
            "sim_seconds": LEAD_S + route.total_duration + settle,
            "wall_s": wall, "wall_clean_s": wall_clean,
        })
    return rows


# ----------------------------------------------------------------------------- models
@dataclass(frozen=True)
class NoiseTerm:
    """The 'max' model of the module docstring."""

    mu_d: float
    sigma_d: float
    a: float
    c: float
    s_m: float

    @classmethod
    def fit(cls, df: pd.DataFrame, min_dominated: int = 10) -> "NoiseTerm":
        """delta is the *effective* perturbation p_noisy - p0 on the runs whose deterministic
        peak exceeds their largest noise-only swing (there the noisy peak is the deterministic
        peak plus noise). The noise sampled exactly at the deterministic peak time misses about
        1 deg, because the noise also shifts the peak in time (checked in the study); it is the
        fallback when fewer than ``min_dominated`` such runs exist."""
        dom = df[df["p0_deg"] > df["noise_max_deg"]]
        d = ((dom["p_noisy_deg"] - dom["p0_deg"]).to_numpy() if len(dom) >= min_dominated
             else df["noise_at_peak_deg"].to_numpy())
        logw = np.log(df["window_s"].to_numpy() / W_REF_S)
        logm = np.log(df["noise_max_deg"].to_numpy())
        A = np.column_stack([np.ones_like(logw), logw])
        (a, c), *_ = np.linalg.lstsq(A, logm, rcond=None)
        resid = logm - A @ np.array([a, c])
        return cls(float(d.mean()), float(d.std(ddof=1)), float(a), float(c),
                   float(resid.std(ddof=2)))

    def sample(self, p0, window_s, rng: np.random.Generator, shaper=None) -> np.ndarray:
        p0 = np.asarray(p0, float)
        w = np.broadcast_to(np.asarray(window_s, float), p0.shape)
        delta = rng.normal(self.mu_d, self.sigma_d, p0.shape)
        M = np.exp(self.a + self.c * np.log(w / W_REF_S) + rng.normal(0.0, self.s_m, p0.shape))
        return np.maximum(np.abs(p0 + delta), M)

    def to_dict(self) -> dict:
        return {"model": "max", **asdict(self)}


@dataclass(frozen=True)
class AdditiveNoise:
    """Baseline: p = p0 + N(mu, sigma^2) (clipped at 0)."""

    mu: float
    sigma: float

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "AdditiveNoise":
        d = df["delta_deg"].to_numpy()
        return cls(float(d.mean()), float(d.std(ddof=1)))

    def sample(self, p0, window_s, rng: np.random.Generator, shaper=None) -> np.ndarray:
        p0 = np.asarray(p0, float)
        return np.maximum(p0 + rng.normal(self.mu, self.sigma, p0.shape), 0.0)

    def to_dict(self) -> dict:
        return {"model": "additive", **asdict(self)}


QUANTILE_TAUS = tuple(np.round(np.arange(1, 20) * 0.05, 2))  # 0.05 ... 0.95
QUANTILE_KNOTS = (6.0, 10.0, 14.0)  # deg: hinge points of the piecewise-linear quantile curves


def _hinge_features(p0, knots, shaper=None, shapers=()) -> np.ndarray:
    p0 = np.asarray(p0, float).ravel()
    cols = [np.ones_like(p0), p0] + [np.maximum(p0 - k, 0.0) for k in knots]
    if shapers:  # a shift of every quantile curve per shaper (plain = reference)
        sh = np.broadcast_to(np.asarray(shaper if shaper is not None else "none"), p0.shape)
        cols += [(sh == name).astype(float) for name in shapers]
    return np.column_stack(cols)


@dataclass(frozen=True)
class QuantileNoise:
    """Data-driven alternative: the conditional quantiles of the noisy peak given p0, each a
    piecewise-linear function of p0 (hinges at ``knots``), fitted by linear quantile regression
    on the paired runs. Sampling draws u ~ U(0, 1) and interpolates the (sorted) quantile curves,
    with linear tails below 5 % and above 95 %. Needs no structural assumption about how the
    noise and the deterministic swing combine; ignores the (weak) window-length dependence."""

    coefs: tuple  # one tuple of coefficients per tau
    taus: tuple = QUANTILE_TAUS
    knots: tuple = QUANTILE_KNOTS
    shapers: tuple = ()  # e.g. ("zv", "zvd"): shaper-specific shifts of the quantile curves

    @classmethod
    def fit(cls, df: pd.DataFrame, taus=QUANTILE_TAUS, knots=QUANTILE_KNOTS,
            shapers=()) -> "QuantileNoise":
        from sklearn.linear_model import QuantileRegressor

        F = _hinge_features(df["p0_deg"], knots, df["shaper"].to_numpy() if shapers else None,
                            tuple(shapers))
        y = df["p_noisy_deg"].to_numpy(float)
        coefs = []
        for t in taus:
            q = QuantileRegressor(quantile=t, alpha=0.0, solver="highs", fit_intercept=False)
            coefs.append(tuple(float(c) for c in q.fit(F, y).coef_))
        return cls(tuple(coefs), tuple(float(t) for t in taus), tuple(float(k) for k in knots),
                   tuple(shapers))

    def quantiles(self, p0, shaper=None) -> np.ndarray:
        """n x len(taus) conditional quantiles, sorted along each row (no crossing)."""
        F = _hinge_features(p0, self.knots, shaper, self.shapers)
        return np.sort(F @ np.asarray(self.coefs).T, axis=1)

    def sample(self, p0, window_s, rng: np.random.Generator, shaper=None) -> np.ndarray:
        p0 = np.asarray(p0, float)
        Q = self.quantiles(p0, shaper)
        taus = np.asarray(self.taus)
        step = taus[1] - taus[0]
        lo = Q[:, :1] - (Q[:, 1:2] - Q[:, :1]) * taus[0] / step
        hi = Q[:, -1:] + (Q[:, -1:] - Q[:, -2:-1]) * (1 - taus[-1]) / step
        Qe = np.hstack([lo, Q, hi])  # on the uniform grid 0, 0.05, ..., 1
        u = rng.uniform(0.0, 1.0, len(Q)) / step
        i = np.minimum(u.astype(int), Qe.shape[1] - 2)
        f = u - i
        rows = np.arange(len(Q))
        out = Qe[rows, i] * (1 - f) + Qe[rows, i + 1] * f
        return np.maximum(out, 0.0).reshape(p0.shape)

    def to_dict(self) -> dict:
        return {"model": "quantile", "coefs": [list(c) for c in self.coefs],
                "taus": list(self.taus), "knots": list(self.knots), "shapers": list(self.shapers)}


def noise_from_dict(d: dict):
    d = dict(d)
    kind = d.pop("model")
    if kind == "quantile":
        return QuantileNoise(tuple(tuple(c) for c in d["coefs"]), tuple(d["taus"]),
                             tuple(d["knots"]), tuple(d.get("shapers", ())))
    return {"max": NoiseTerm, "additive": AdditiveNoise}[kind](**d)


def crps_from_samples(samples: np.ndarray, y: float) -> float:
    """Continuous ranked probability score of a sample forecast (lower is better)."""
    s = np.sort(np.asarray(samples, float))
    n = len(s)
    term1 = np.mean(np.abs(s - y))
    term2 = np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * n)
    return float(term1 - term2)


def score_noise_model(model, df: pd.DataFrame, n_draws: int = 2000, seed: int = 0) -> dict:
    """Probabilistic score of a noise model on noisy runs it was not fitted to: mean CRPS,
    the PIT coverage of the 5-95 % interval, and the error of P(p > 15 deg)."""
    rng = np.random.default_rng(seed)
    crps, inside, pex_model = [], [], []
    for _, r in df.iterrows():
        s = model.sample(np.full(n_draws, r["p0_deg"]), r["window_s"], rng, shaper=r["shaper"])
        crps.append(crps_from_samples(s, r["p_noisy_deg"]))
        lo, hi = np.quantile(s, [0.05, 0.95])
        inside.append(lo <= r["p_noisy_deg"] <= hi)
        pex_model.append(np.mean(s > 15.0))
    pex_true = float(np.mean(df["p_noisy_deg"] > 15.0))
    return {"crps_deg": float(np.mean(crps)), "coverage_90": float(np.mean(inside)),
            "p_exceed15_model": float(np.mean(pex_model)), "p_exceed15_data": pex_true}
