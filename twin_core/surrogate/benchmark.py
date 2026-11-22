"""A fair benchmark of the surrogate model families (train / validation / test protocol).

Protocol (fixed before any model was fitted; ``experiments/surrogate_benchmark.py`` runs it):

1. **Splits.** Per shaper, TEST = the rows with ``split == "test"`` (fixed at design time). From
   the ``train`` rows a seeded VALIDATION set of 20 % *of the design* is drawn (25 % of the
   train rows), so train / validation / test = 60 / 20 / 20 % of every design. ``make_splits``
   is a pure function of the case ids and the seed; the same split serves every family.
2. **Search.** Every family gets the same budget of ``BUDGET`` = 60 configurations per
   (shaper, output) task. Small, structured spaces are searched as an exhaustive grid of exactly
   60 (polynomial, RBF, GP); large spaces (neural network, gradient boosting) by a seeded random
   search: ``STAGE1`` = 40 configurations drawn from the prior (the same 40 for every task),
   then 20 local mutations of the task's five best (``mutate``). Every configuration is fitted
   on TRAIN only and scored on VALIDATION; scalers live inside the models (fitted on the rows
   passed to ``fit``); early stopping of the networks uses an inner split of TRAIN.
3. **Selection** (``select_config``): the lowest validation RMSE, except that configurations
   whose RMSE exceeds the best by no more than one paired-bootstrap standard error of the
   difference (validation rows resampled) are "within noise", and the simplest of those is
   taken (the one-standard-error rule of Breiman et al. / Hastie et al.; ``complexity``).
4. **Test once.** The chosen configuration is refitted on TRAIN + VALIDATION and scored on TEST.

Metrics follow the report (``e = prediction - truth``): bias, RMSE, MAE, MaxAE, R^2, NRMSE
(``point_metrics``); for a Gaussian predictive N(mu, sd^2), coverage of +-1 sd and +-2 sd,
sharpness (mean sd), CRPS (closed form), NLL, the calibration curve and its mean absolute error,
and Spearman rho(|e|, sd) (``prob_metrics``).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import norm, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    Hyperparameter,
    Kernel,
    Matern,
    NormalizedKernelMixin,
    StationaryKernelMixin,
    WhiteKernel,
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from twin_core.decision.routes import SHAPERS

from .domain import input_names
from .train import delivery_target

SEED = 541
VAL_FRAC_OF_DESIGN = 0.20
BUDGET = 60
STAGE1 = 40
TOP_K = 5
FAMILIES = ("poly", "rbf", "gp", "nn", "hgb")
PROBABILISTIC = ("gp", "nn")  # families with their own input-dependent predictive std
OUTPUTS = ("peak", "delivery")
TASKS = tuple((s, o) for o in OUTPUTS for s in SHAPERS)
ROLES = ("train", "val", "test")


# ============================================================================= 1. splits
def make_splits(df: pd.DataFrame, seed: int = SEED,
                val_frac_of_design: float = VAL_FRAC_OF_DESIGN) -> pd.DataFrame:
    """One row per case: case_id, shaper, role in {train, val, test}. TEST = the design-time
    test rows; VALIDATION = a seeded draw from the design-time train rows of
    round(val_frac_of_design x design size) cases per shaper. Independent of the row order."""
    out = []
    for k, shaper in enumerate(SHAPERS):
        sub = df[df["shaper"] == shaper].sort_values("case_id")
        train_ids = sub.loc[sub["split"] == "train", "case_id"].to_numpy()
        n_val = int(round(val_frac_of_design * len(sub)))
        if not 0 < n_val < len(train_ids):
            raise ValueError(f"{shaper}: cannot draw {n_val} validation rows from "
                             f"{len(train_ids)} train rows")
        val = set(np.random.default_rng([seed, k]).choice(train_ids, n_val, replace=False))
        role = np.where(sub["split"].to_numpy() == "test", "test",
                        np.where(sub["case_id"].isin(val).to_numpy(), "val", "train"))
        out.append(pd.DataFrame({"case_id": sub["case_id"].to_numpy(), "shaper": shaper,
                                 "role": role}))
    return pd.concat(out, ignore_index=True)


class BenchmarkData:
    """The design data with their benchmark roles. ``arrays`` is the only way models get data."""

    def __init__(self, df: pd.DataFrame, splits: pd.DataFrame):
        roles = splits.set_index("case_id")["role"]
        if not df["case_id"].is_unique or not roles.index.is_unique:
            raise ValueError("case ids must be unique")
        if set(df["case_id"]) != set(roles.index):
            raise ValueError("the splits do not cover exactly the design cases")
        self.df = df.assign(role=df["case_id"].map(roles).to_numpy())
        bad = (self.df["role"] == "test") != (self.df["split"] == "test")
        if bad.any():
            raise ValueError("benchmark test rows must be exactly the design-time test rows")

    def arrays(self, shaper: str, output: str, roles=("train",)):
        """(X, y, case_ids) of one task for the given roles (rows sorted by case id)."""
        roles = (roles,) if isinstance(roles, str) else tuple(roles)
        if not set(roles) <= set(ROLES):
            raise ValueError(f"roles must be within {ROLES}")
        sub = self.df[(self.df["shaper"] == shaper) & self.df["role"].isin(roles)]
        sub = sub.sort_values("case_id")
        X = sub[list(input_names(shaper))].to_numpy(float)
        if output == "peak":
            y = sub["peak_swing_deg"].to_numpy(float)
        elif output == "delivery":
            y = np.asarray(delivery_target(sub), float)
        else:
            raise ValueError(f"unknown output '{output}'")
        return X, y, sub["case_id"].to_numpy()


# ============================================================================= 2. metrics
def point_metrics(y, mu) -> dict:
    """Bias (mean of e = mu - y), RMSE, MAE, MaxAE, R^2 and NRMSE (RMSE / range of y)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    e = mu - y
    rng = float(y.max() - y.min())
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(e**2)))
    return {"bias": float(e.mean()), "rmse": rmse, "mae": float(np.mean(np.abs(e))),
            "maxae": float(np.max(np.abs(e))),
            "r2": 1.0 - float(np.sum(e**2)) / ss_tot if ss_tot > 0 else math.nan,
            "nrmse": rmse / rng if rng > 0 else math.nan, "n": int(len(y))}


def crps_gaussian(y, mu, sd) -> np.ndarray:
    """CRPS of N(mu, sd^2) at y (closed form, Gneiting & Raftery 2007), per point."""
    y, mu, sd = (np.asarray(v, float) for v in (y, mu, sd))
    z = (y - mu) / sd
    return sd * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))


def nll_gaussian(y, mu, sd) -> np.ndarray:
    y, mu, sd = (np.asarray(v, float) for v in (y, mu, sd))
    return 0.5 * np.log(2.0 * math.pi * sd**2) + 0.5 * ((y - mu) / sd) ** 2


CAL_LEVELS = np.round(np.linspace(0.01, 0.99, 99), 2)


def calibration_curve(y, mu, sd, levels=CAL_LEVELS) -> np.ndarray:
    """Observed fraction of points inside the central interval of every nominal probability."""
    az = np.abs(np.asarray(y, float) - np.asarray(mu, float)) / np.asarray(sd, float)
    return np.array([np.mean(az <= norm.ppf(0.5 + p / 2.0)) for p in np.asarray(levels)])


def prob_metrics(y, mu, sd) -> dict:
    """Uncertainty scores of a Gaussian predictive N(mu, sd^2)."""
    y, mu, sd = (np.asarray(v, float) for v in (y, mu, sd))
    az = np.abs(mu - y) / sd
    curve = calibration_curve(y, mu, sd)
    const = np.ptp(sd) <= 1e-12 * max(float(np.max(sd)), 1e-300)
    return {"cov1": float(np.mean(az <= 1.0)), "cov2": float(np.mean(az <= 2.0)),
            "sharpness": float(np.mean(sd)), "crps": float(np.mean(crps_gaussian(y, mu, sd))),
            "nll": float(np.mean(nll_gaussian(y, mu, sd))),
            "cal_err": float(np.mean(np.abs(curve - CAL_LEVELS))),
            "spearman": math.nan if const else float(spearmanr(np.abs(mu - y), sd).statistic)}


def pooled_rmse(rmse_by_task: dict, n_by_task: dict) -> float:
    return float(np.sqrt(sum(rmse_by_task[k] ** 2 * n_by_task[k] for k in rmse_by_task)
                         / sum(n_by_task[k] for k in rmse_by_task)))


# ============================================================================= 3. models
class RationalQuadraticARD(StationaryKernelMixin, NormalizedKernelMixin, Kernel):
    """Rational quadratic kernel (1 + d^2 / (2 alpha))^-alpha with one length scale per input
    (scikit-learn's RationalQuadratic is isotropic only). Gradients in log-hyperparameters, in
    scikit-learn's (alphabetical) order: alpha, then the length scales."""

    def __init__(self, length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-2, 1e3),
                 alpha_bounds=(1e-3, 1e3)):
        self.length_scale = length_scale
        self.alpha = alpha
        self.length_scale_bounds = length_scale_bounds
        self.alpha_bounds = alpha_bounds

    @property
    def anisotropic(self):
        return np.iterable(self.length_scale) and len(self.length_scale) > 1

    @property
    def hyperparameter_length_scale(self):
        if self.anisotropic:
            return Hyperparameter("length_scale", "numeric", self.length_scale_bounds,
                                  len(self.length_scale))
        return Hyperparameter("length_scale", "numeric", self.length_scale_bounds)

    @property
    def hyperparameter_alpha(self):
        return Hyperparameter("alpha", "numeric", self.alpha_bounds)

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.atleast_2d(X)
        ls = np.asarray(self.length_scale, float)
        a = float(self.alpha)
        Xs = X / ls
        if Y is None:
            d2 = squareform(pdist(Xs, "sqeuclidean"))
        else:
            if eval_gradient:
                raise ValueError("gradient only for Y=None")
            d2 = cdist(Xs, np.atleast_2d(Y) / ls, "sqeuclidean")
        base = 1.0 + d2 / (2.0 * a)
        K = base**-a
        if not eval_gradient:
            return K
        grads = []
        if not self.hyperparameter_alpha.fixed:
            grads.append((K * (-a * np.log(base) + d2 / (2.0 * base)))[..., None])
        if not self.hyperparameter_length_scale.fixed:
            w = base ** (-a - 1.0)
            if self.anisotropic:
                grads.append(w[..., None] * (Xs[:, None, :] - Xs[None, :, :]) ** 2)
            else:
                grads.append((w * d2)[..., None])
        return K, (np.dstack(grads) if grads else np.empty(K.shape + (0,)))

    def __repr__(self):
        ls = np.atleast_1d(self.length_scale)
        return (f"RationalQuadraticARD(alpha={self.alpha:.3g}, length_scale=["
                + ", ".join(f"{v:.3g}" for v in ls) + "])")


class _ConstSigma:
    """Deterministic models: ``predict(return_std=True)`` gives a constant std (``sigma``), set by
    ``attach_cv_sigma`` from a K-fold CV of the model's own training rows (NaN until then)."""

    sigma = math.nan

    def predict(self, X, return_std=False):
        mu = self._predict(np.atleast_2d(np.asarray(X, float)))
        return (mu, np.full(len(mu), self.sigma)) if return_std else mu


class PolyRidge(_ConstSigma):
    """Total-degree polynomial on standardised inputs; the monomials are standardised too and
    solved by ridge regression (alpha = 0: minimum-norm least squares); unpenalised intercept."""

    def __init__(self, degree: int, alpha: float):
        self.degree, self.alpha = int(degree), float(alpha)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.sx = StandardScaler().fit(X)
        self.pf = PolynomialFeatures(self.degree, include_bias=False).fit(self.sx.transform(X))
        P = self.pf.transform(self.sx.transform(X))
        self.sp = StandardScaler().fit(P)
        Z = self.sp.transform(P)
        self.ym = float(y.mean())
        r = y - self.ym
        n, p = Z.shape
        if self.alpha == 0.0:
            self.coef = np.linalg.lstsq(Z, r, rcond=None)[0]
        elif p <= n:
            self.coef = cho_solve(cho_factor(Z.T @ Z + self.alpha * np.eye(p)), Z.T @ r)
        else:  # dual form for p > n
            self.coef = Z.T @ cho_solve(cho_factor(Z @ Z.T + self.alpha * np.eye(n)), r)
        self.n_terms = p + 1
        return self

    def _predict(self, X):
        return self.sp.transform(self.pf.transform(self.sx.transform(X))) @ self.coef + self.ym


class RbfModel(_ConstSigma):
    """scipy RBFInterpolator on standardised inputs (default polynomial tail of each kernel)."""

    def __init__(self, kernel: str, smoothing: float, epsilon: float | None = None):
        self.kernel, self.smoothing, self.epsilon = kernel, float(smoothing), epsilon

    def fit(self, X, y):
        self.sx = StandardScaler().fit(X)
        kw = {} if self.epsilon is None else {"epsilon": float(self.epsilon)}
        self.rbf = RBFInterpolator(self.sx.transform(X), np.asarray(y, float), kernel=self.kernel,
                                   smoothing=self.smoothing, **kw)
        return self

    def _predict(self, X):
        return self.rbf(self.sx.transform(X))


class HgbModel(_ConstSigma):
    """scikit-learn HistGradientBoostingRegressor (squared error), optional log target."""

    def __init__(self, seed: int = 0, log_target: bool = False, **params):
        self.seed, self.log_target, self.params = seed, bool(log_target), params

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingRegressor

        y = np.asarray(y, float)
        self.model = HistGradientBoostingRegressor(early_stopping=False, random_state=self.seed,
                                                   **self.params)
        self.model.fit(np.asarray(X, float), np.log(y) if self.log_target else y)
        return self

    def _predict(self, X):
        p = self.model.predict(X)
        return np.exp(p) if self.log_target else p


GP_KERNELS = ("matern12", "matern32", "matern52", "rbf", "rq")
GP_STRUCTURES = ("single", "linear", "two_scale")


class KernelGp:
    """Gaussian process with a configurable kernel: amplitude x base kernel (isotropic or ARD),
    optionally + a linear trend (amplitude x DotProduct) or + a second component of the same
    family with its own amplitude and length scales (two scales), always + white noise;
    normalised targets, identity or log target, marginal likelihood with restarts. The std
    includes the white noise (the std of a new simulation result, as the deployed GP)."""

    def __init__(self, kernel="matern52", ard=True, structure="single", target="identity",
                 restarts=3, seed=0):
        self.kernel, self.ard, self.structure = kernel, bool(ard), structure
        self.target, self.restarts, self.seed = target, int(restarts), int(seed)

    def _base(self, d, scale=1.0):
        ls = np.full(d, scale) if self.ard else scale
        b = (1e-2, 1e3)
        if self.kernel.startswith("matern"):
            nu = {"matern12": 0.5, "matern32": 1.5, "matern52": 2.5}[self.kernel]
            return Matern(ls, b, nu=nu)
        if self.kernel == "rbf":
            return RBF(ls, b)
        if self.kernel == "rq":
            return RationalQuadraticARD(ls, 1.0, b, (1e-3, 1e3))
        raise ValueError(f"unknown GP kernel '{self.kernel}'")

    def make_kernel(self, d: int):
        k = ConstantKernel(1.0, (1e-3, 1e3)) * self._base(d)
        if self.structure == "linear":
            k = k + ConstantKernel(0.1, (1e-5, 1e2)) * DotProduct(1.0, (1e-3, 1e2))
        elif self.structure == "two_scale":
            k = k + ConstantKernel(0.1, (1e-5, 1e3)) * self._base(d, 0.3)
        elif self.structure != "single":
            raise ValueError(f"unknown GP structure '{self.structure}'")
        return k + WhiteKernel(1e-3, (1e-8, 1.0))

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if self.target == "log" and np.any(y <= 0):
            raise ValueError("log target needs y > 0")
        self.sx = StandardScaler().fit(X)
        self.gp = GaussianProcessRegressor(self.make_kernel(X.shape[1]), normalize_y=True,
                                           n_restarts_optimizer=self.restarts,
                                           random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.sx.transform(X), np.log(y) if self.target == "log" else y)
        return self

    @property
    def n_hyper(self) -> int:
        return int(len(self.gp.kernel_.theta)) if hasattr(self, "gp") else -1

    def predict(self, X, return_std=False):
        Xs = self.sx.transform(np.atleast_2d(np.asarray(X, float)))
        mu, sd = self.gp.predict(Xs, return_std=True)
        if self.target == "log":
            med = np.exp(mu)
            mu, sd = med, med * sd
        return (mu, sd) if return_std else mu


def gp_n_hyper(params: dict, d: int) -> int:
    """Number of kernel hyperparameters of a GP configuration (its complexity)."""
    base = (d if params["ard"] else 1) + (1 if params["kernel"] == "rq" else 0)
    extra = {"single": 0, "linear": 2, "two_scale": 1 + base}[params["structure"]]
    return 1 + base + extra + 1


# ---------------------------------------------------------------------------- search spaces
POLY_DEGREES = (1, 2, 3, 4, 5, 6)
POLY_ALPHAS = (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0)
RBF_POLYHARMONIC = ("thin_plate_spline", "cubic", "quintic")
RBF_SMOOTH_PH = (0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
RBF_SHAPE = ("multiquadric", "gaussian")
RBF_EPSILONS = (0.2, 0.5, 1.0)
RBF_SMOOTH_SHAPE = (0.0, 1e-3, 1e-2, 0.1, 1.0)

NN_SPACE = {
    "depth": (1, 2, 3, 4),
    "width": (16, 32, 64, 128, 256),
    "activation": ("relu", "gelu", "silu", "tanh"),
    "residual": (False, True),
    "layernorm": (False, True),
    "head": ("mse", "nll", "beta_nll"),
    "optimizer": ("adam", "adamw", "lbfgs"),
    "lr": ("loguniform", 3e-4, 3e-2),  # Adam / AdamW only
    "weight_decay": ("loguniform", 1e-7, 1e-2),
    "batch_size": (32, 64, 128, 0),  # Adam / AdamW only; 0 = full batch
    "budget": (0, 1, 2),  # max steps: Adam (3000, 6000, 12000), L-BFGS iterations (1000, 2000, 4000)
    "log_target": (False, True),
    "refit_full": (False, True),
    "init": ("torch", "xavier"),
}
NN_STEPS = {"adam": (3000, 6000, 12000), "adamw": (3000, 6000, 12000), "lbfgs": (1000, 2000, 4000)}
NN_MEMBERS = 5

HGB_SPACE = {
    "learning_rate": ("loguniform", 0.01, 0.3),
    "max_iter": (200, 500, 1000, 2000),
    "max_leaf_nodes": (7, 15, 31, 63),
    "min_samples_leaf": (2, 5, 10, 20),
    "l2_regularization": ("loguniform", 1e-4, 10.0),
    "max_features": (0.5, 0.75, 1.0),
    "log_target": (False, True),
}
RANDOM_SPACES = {"nn": NN_SPACE, "hgb": HGB_SPACE}


def grid_configs(family: str) -> list[dict]:
    """The exhaustive grids of the structured families (exactly BUDGET configurations each)."""
    if family == "poly":
        out = [{"degree": d, "alpha": a} for d in POLY_DEGREES for a in POLY_ALPHAS]
    elif family == "rbf":
        out = [{"kernel": k, "epsilon": None, "smoothing": s}
               for k in RBF_POLYHARMONIC for s in RBF_SMOOTH_PH]
        out += [{"kernel": k, "epsilon": e, "smoothing": s}
                for k in RBF_SHAPE for e in RBF_EPSILONS for s in RBF_SMOOTH_SHAPE]
    elif family == "gp":
        out = [{"kernel": k, "ard": a, "structure": st, "target": t}
               for k in GP_KERNELS for a in (False, True) for st in GP_STRUCTURES
               for t in ("identity", "log")]
    else:
        raise ValueError(f"'{family}' is not a grid family")
    assert len(out) == BUDGET, (family, len(out))
    return out


def _draw(spec, rng):
    if isinstance(spec, tuple) and spec and spec[0] == "loguniform":
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    return spec[int(rng.integers(len(spec)))]


def _normalise(family: str, p: dict) -> dict:
    """Make irrelevant settings canonical (so duplicates are recognised)."""
    p = dict(p)
    if family == "nn":
        if p["optimizer"] == "lbfgs":
            p["lr"], p["batch_size"] = None, None
        if p["depth"] == 1:
            p["residual"] = False
    return p


def sample_config(family: str, rng) -> dict:
    return _normalise(family, {k: _draw(v, rng) for k, v in RANDOM_SPACES[family].items()})


def random_configs(family: str, n: int = STAGE1, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng([seed, FAMILIES.index(family), 1])
    out, seen = [], set()
    while len(out) < n:
        c = sample_config(family, rng)
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def mutate(family: str, parent: dict, rng, n_changes: int | None = None) -> dict:
    """A local move: 1 or 2 settings changed. Numbers on a log scale move by a factor
    exp(N(0, 0.7)) (clipped to the range), ordinal settings move one step, categorical
    settings are redrawn among the other values."""
    space = RANDOM_SPACES[family]
    child = dict(parent)
    keys = [k for k in space if not (family == "nn" and parent.get("optimizer") == "lbfgs"
                                     and k in ("lr", "batch_size"))]
    n_changes = n_changes or int(rng.integers(1, 3))
    for k in rng.choice(keys, size=min(n_changes, len(keys)), replace=False):
        spec = space[k]
        if spec[0] == "loguniform":
            lo, hi = spec[1], spec[2]
            v = child.get(k)
            v = _draw(spec, rng) if v is None else v * float(np.exp(rng.normal(0.0, 0.7)))
            child[k] = float(np.clip(v, lo, hi))
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in spec) and \
                k not in ("batch_size",):
            vals = sorted(spec)
            i = vals.index(child[k]) if child.get(k) in vals else int(rng.integers(len(vals)))
            j = int(np.clip(i + rng.choice((-1, 1)), 0, len(vals) - 1))
            child[k] = vals[j] if j != i else vals[(i + 1) % len(vals) if i == 0 else i - 1]
        else:
            others = [v for v in spec if v != child.get(k)]
            child[k] = others[int(rng.integers(len(others)))]
    if family == "nn":
        if child["optimizer"] != "lbfgs":  # e.g. after a switch away from L-BFGS
            if child.get("lr") is None:
                child["lr"] = _draw(space["lr"], rng)
            if child.get("batch_size") is None:
                child["batch_size"] = _draw(space["batch_size"], rng)
    return _normalise(family, child)


def nn_config(params: dict):
    from .nn import NNConfig

    opt = params["optimizer"]
    return NNConfig(depth=int(params["depth"]), width=int(params["width"]),
                    activation=params["activation"], residual=bool(params["residual"]),
                    layernorm=bool(params["layernorm"]), head=params["head"], optimizer=opt,
                    lr=1.0 if opt == "lbfgs" else float(params["lr"]),
                    weight_decay=float(params["weight_decay"]),
                    batch_size=0 if opt == "lbfgs" else int(params["batch_size"]),
                    max_steps=NN_STEPS[opt][int(params["budget"])],
                    log_target=bool(params["log_target"]), refit_full=bool(params["refit_full"]),
                    init=params["init"], members=NN_MEMBERS)


def build_model(family: str, params: dict, seed: int = 0):
    if family == "poly":
        return PolyRidge(params["degree"], params["alpha"])
    if family == "rbf":
        return RbfModel(params["kernel"], params["smoothing"], params.get("epsilon"))
    if family == "gp":
        return KernelGp(params["kernel"], params["ard"], params["structure"], params["target"],
                        restarts=3, seed=seed)
    if family == "nn":
        from .nn import NnEnsembleSurrogate

        return NnEnsembleSurrogate(nn_config(params), seed=seed)
    if family == "hgb":
        p = {k: v for k, v in params.items() if k != "log_target"}
        p["max_iter"], p["max_leaf_nodes"] = int(p["max_iter"]), int(p["max_leaf_nodes"])
        p["min_samples_leaf"] = int(p["min_samples_leaf"])
        return HgbModel(seed=seed, log_target=params["log_target"], **p)
    raise ValueError(f"unknown family '{family}'")


def complexity(family: str, params: dict, d: int) -> tuple:
    """Order used by the parsimony rule (smaller = simpler)."""
    if family == "poly":
        from math import comb

        return (comb(d + params["degree"], params["degree"]), -params["alpha"])
    if family == "rbf":
        return (-params["smoothing"], 0 if params.get("epsilon") is None else 1)
    if family == "gp":
        return (gp_n_hyper(params, d),)
    if family == "nn":
        return (nn_config(params).n_params(d),)
    if family == "hgb":
        return (int(params["max_iter"]) * int(params["max_leaf_nodes"]),)
    raise ValueError(family)


def attach_cv_sigma(family: str, params: dict, X, y, folds: int = 5, seed: int = SEED,
                    model=None):
    """Constant predictive std of a deterministic model: its K-fold CV RMSE on its own training
    rows (no other data). Returns the model (refitted on all rows if ``model`` is None)."""
    from sklearn.model_selection import KFold

    X, y = np.asarray(X, float), np.asarray(y, float)
    sq = np.empty(len(y))
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        sq[va] = (y[va] - build_model(family, params).fit(X[tr], y[tr]).predict(X[va])) ** 2
    model = model or build_model(family, params).fit(X, y)
    model.sigma = float(np.sqrt(sq.mean()))
    return model


# ============================================================================= 4. search
def evaluate_config(family: str, params: dict, data: BenchmarkData, shaper: str, output: str,
                    seed: int = 0) -> dict:
    """Fit one configuration on TRAIN and score it on VALIDATION (the test rows are never read)."""
    Xtr, ytr, _ = data.arrays(shaper, output, "train")
    Xva, yva, _ = data.arrays(shaper, output, "val")
    t0 = time.perf_counter()
    status, extra = "ok", {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_model(family, params, seed).fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            if family in PROBABILISTIC:
                mu, sd = model.predict(Xva, return_std=True)
            else:
                mu, sd = model.predict(Xva), None
        mu = np.asarray(mu, float)
        if not np.all(np.isfinite(mu)):
            raise FloatingPointError("non-finite validation prediction")
        scores = point_metrics(yva, mu)
        if sd is not None:
            sd = np.asarray(sd, float)
            if np.all(np.isfinite(sd)) and np.all(sd > 0):
                scores.update(prob_metrics(yva, mu, sd))
        if family == "gp":
            extra["kernel_fitted"] = repr(model.gp.kernel_)
            extra["lml"] = float(model.gp.log_marginal_likelihood_value_)
        if family == "nn":
            extra["n_params"] = model.n_params
            extra["train_info"] = json.dumps({k: (v if not isinstance(v, dict) else
                                                  {kk: vv for kk, vv in v.items()})
                                              for k, v in model.train_info.items()},
                                             default=float)
    except Exception as exc:  # noqa: BLE001 - a failed configuration is a result, logged
        fit_s, mu, sd = time.perf_counter() - t0, None, None
        status, scores = f"failed: {type(exc).__name__}: {str(exc)[:160]}", {"rmse": math.inf}
    return {"family": family, "shaper": shaper, "output": output, "params": params,
            "status": status, "fit_s": fit_s, "n_train": len(ytr), "n_val": len(yva),
            **{f"val_{k}": v for k, v in scores.items() if k != "n"},
            "val_pred": None if mu is None else mu.tolist(),
            "val_sd": None if sd is None else np.asarray(sd, float).tolist(), **extra}


def stage2_configs(family: str, stage1_rows: list[dict], task_index: int, seed: int = SEED,
                   n: int = BUDGET - STAGE1, top_k: int = TOP_K) -> list[dict]:
    """Local refinement: ``n`` mutations of the task's ``top_k`` best stage-1 configurations
    (by validation RMSE), round-robin over the parents, no duplicates."""
    ok = [r for r in stage1_rows if np.isfinite(r["val_rmse"])]
    parents = [r["params"] for r in sorted(ok, key=lambda r: (r["val_rmse"], r["config_id"]))[:top_k]]
    rng = np.random.default_rng([seed, FAMILIES.index(family), task_index, 2])
    seen = {json.dumps(r["params"], sort_keys=True) for r in stage1_rows}
    out = []
    j = 0
    while len(out) < n:
        child = mutate(family, parents[j % len(parents)], rng)
        key = json.dumps(child, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(child)
            j += 1
    return out


# ============================================================================= 5. selection
def bootstrap_indices(n: int, n_boot: int, seed: int, strata=None) -> np.ndarray:
    """(n_boot x n) resampling indices; within each stratum if ``strata`` is given."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata = np.asarray(strata)
    cols = []
    for s in pd.unique(strata):
        idx = np.where(strata == s)[0]
        cols.append(idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))])
    return np.concatenate(cols, axis=1)


def select_config(rows: list[dict], y_val, complexity_of, rule: str = "1se", n_boot: int = 2000,
                  seed: int = SEED) -> dict:
    """Choose among the configurations of one (family, task) from their validation predictions.

    ``rows``: dicts with config_id, val_pred (list) and val_rmse; ``complexity_of(row)`` gives a
    sortable complexity. ``rule="min"``: the lowest validation RMSE. ``rule="1se"``: among the
    configurations whose RMSE exceeds the best by at most one paired-bootstrap standard error of
    the difference, the simplest (ties: the lower RMSE)."""
    y = np.asarray(y_val, float)
    ok = [r for r in rows if r.get("val_pred") is not None and np.isfinite(r["val_rmse"])]
    if not ok:
        raise ValueError("no successful configuration")
    best = min(ok, key=lambda r: (r["val_rmse"], r["config_id"]))
    if rule == "min":
        return {"chosen": best["config_id"], "best": best["config_id"], "within_noise": [best["config_id"]],
                "rule": rule}
    idx = bootstrap_indices(len(y), n_boot, seed)
    eb = (np.asarray(best["val_pred"]) - y)[idx]
    rb = np.sqrt(np.mean(eb**2, axis=1))
    within, table = [], []
    for r in ok:
        er = (np.asarray(r["val_pred"]) - y)[idx]
        d = np.sqrt(np.mean(er**2, axis=1)) - rb
        diff, se = r["val_rmse"] - best["val_rmse"], float(np.std(d, ddof=1))
        table.append({"config_id": r["config_id"], "diff": diff, "se": se})
        if diff <= se:
            within.append(r)
    chosen = min(within, key=lambda r: (complexity_of(r), r["val_rmse"], r["config_id"]))
    return {"chosen": chosen["config_id"], "best": best["config_id"],
            "within_noise": [r["config_id"] for r in within], "rule": rule,
            "se_of_chosen": next(t["se"] for t in table if t["config_id"] == chosen["config_id"]),
            "diff_of_chosen": chosen["val_rmse"] - best["val_rmse"]}


# ============================================================================= 6. comparison
def paired_bootstrap_rmse_diff(y, pred_a, pred_b, n_boot: int = 10_000, seed: int = SEED,
                               strata=None, level: float = 0.95) -> dict:
    """RMSE(a) - RMSE(b) on the same rows, with a percentile bootstrap CI over the rows (paired:
    both models see the same resample; stratified by ``strata`` if given)."""
    y, a, b = (np.asarray(v, float) for v in (y, pred_a, pred_b))
    idx = bootstrap_indices(len(y), n_boot, seed, strata)
    ra = np.sqrt(np.mean((a - y)[idx] ** 2, axis=1))
    rb = np.sqrt(np.mean((b - y)[idx] ** 2, axis=1))
    d = ra - rb
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return {"rmse_a": float(np.sqrt(np.mean((a - y) ** 2))),
            "rmse_b": float(np.sqrt(np.mean((b - y) ** 2))),
            "diff": float(np.sqrt(np.mean((a - y) ** 2)) - np.sqrt(np.mean((b - y) ** 2))),
            "ci_lo": float(lo), "ci_hi": float(hi), "p_a_better": float(np.mean(d < 0)),
            "rel_diff": float(np.sqrt(np.mean((a - y) ** 2)) / np.sqrt(np.mean((b - y) ** 2)) - 1)}


@dataclass
class Timing:
    decision_s: float
    per_prediction_us: float
    single_call_ms: float
    n_predictions: int


def decision_timing(forecaster, repeats: int = 7, seed: int = SEED) -> Timing:
    """Median wall time of one full decision: 27 routes (9 durations 1.2..3.4 s x 3 shapers, 1 m,
    shapers designed from the nominal belief) x 200 belief samples, through
    ``SurrogateForecaster.forecast_many`` (model draws and noise term included), as in the
    surrogate study; plus the median time of one single-row prediction."""
    from twin_core.decision.api import PayloadBelief

    from .validation_cases import NOMINAL, designed_route

    belief = PayloadBelief(**NOMINAL)
    routes = [designed_route(1.0, float(T), s, NOMINAL)
              for T in np.round(np.linspace(1.2, 3.4, 9), 3) for s in SHAPERS]
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forecaster.forecast_many(routes, belief, 200, rng)  # warm-up
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            forecaster.forecast_many(routes, belief, 200, rng)
            times.append(time.perf_counter() - t)
        x1 = forecaster.route_inputs(routes[1], belief.sample(1, rng))[0]
        single = []
        for _ in range(50):
            t = time.perf_counter()
            forecaster.predict("zv", x1)
            single.append(time.perf_counter() - t)
    n_pred = len(routes) * 200
    med = float(np.median(times))
    return Timing(med, 1e6 * med / n_pred, 1e3 * float(np.median(single)), n_pred)
