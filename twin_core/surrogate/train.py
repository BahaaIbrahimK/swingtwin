"""From the generated dataset to fitted surrogates and a ready ``SurrogateForecaster``.

Delivery times that did not settle within the data's hold (``censored``) are imputed at that
horizon (total route duration + hold): a lower bound, which is enough because the forecaster
reports every delivery beyond its own (shorter) horizon as ``inf``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from twin_core.decision.routes import SHAPERS

from .forecaster import OutputModels, SurrogateForecaster
from .models import (
    GpSurrogate,
    LogTarget,
    select_gp_target,
    select_mlp,
    select_polynomial,
    select_rbf,
)
from .domain import input_names


def delivery_target(sub: pd.DataFrame, after_route: bool = False) -> np.ndarray:
    d = np.where(sub["censored"].to_numpy(bool), sub["total_duration_s"] + sub["settle_s"],
                 sub["delivery_time_s"])
    return d - sub["total_duration_s"].to_numpy() if after_route else d


def arrays(df: pd.DataFrame, shaper: str, split: str | None = "train", after_route=False):
    sub = df[df["shaper"] == shaper]
    if split is not None:
        sub = sub[sub["split"] == split]
    X = sub[list(input_names(shaper))].to_numpy(float)
    return X, sub["peak_swing_deg"].to_numpy(float), delivery_target(sub, after_route), sub


def make_model(family: str, X, y, seed: int = 0, cv_std: bool = True, gp_restarts: int = 2,
               poly_degrees=range(1, 6), gp_target: str = "identity"):
    """Fit one surrogate of ``family`` with its training-only selection rule. ``gp_target`` is
    'identity', 'log' or 'cv' (choose between the two by training CV)."""
    if family == "poly":
        return select_polynomial(X, y, poly_degrees, seed=seed).best
    if family == "rbf":
        return select_rbf(X, y, seed=seed).best
    if family == "gp":
        if gp_target == "cv":
            gp_target = select_gp_target(X, y, seed=seed).best
        gp = GpSurrogate(n_restarts=gp_restarts, seed=seed)
        return (LogTarget(gp) if gp_target == "log" else gp).fit(X, y)
    if family == "mlp":
        return select_mlp(X, y, seed=seed, cv_std=cv_std).best
    raise ValueError(f"unknown model family '{family}'")


def fit_output_models(df: pd.DataFrame, shaper: str, family: str = "gp", n_train: int | None = None,
                      seed: int = 0, delivery_after_route: bool = False, **kw) -> OutputModels:
    X, peak, deliv, _ = arrays(df, shaper, "train", delivery_after_route)
    if n_train is not None and n_train < len(X):
        idx = np.random.default_rng(seed).choice(len(X), n_train, replace=False)
        X, peak, deliv = X[idx], peak[idx], deliv[idx]
    return OutputModels(make_model(family, X, peak, seed, **kw),
                        make_model(family, X, deliv, seed, **kw), delivery_after_route)


def build_forecaster(df: pd.DataFrame, vehicle_mass: float, family: str = "gp",
                     n_train: int | None = None, seed: int = 0, delivery_after_route=False,
                     noise=None, **forecaster_kw) -> SurrogateForecaster:
    models = {s: fit_output_models(df, s, family, n_train, seed, delivery_after_route)
              for s in SHAPERS}
    meta = {"family": family, "n_train": {s: int(((df.shaper == s) & (df.split == "train")).sum())
                                          if n_train is None else n_train for s in SHAPERS}}
    return SurrogateForecaster(models, vehicle_mass, noise=noise, meta=meta, **forecaster_kw)
