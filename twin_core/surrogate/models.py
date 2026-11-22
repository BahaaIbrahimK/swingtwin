"""Surrogate model families, all with one interface: ``fit(X, y)``, ``predict(X, return_std)``.

Every model standardises its inputs with a scaler fitted inside ``fit`` (so in cross-validation
each fold learns its own scaling: no leakage from held-out rows). Hyperparameters that need a
choice (polynomial degree, RBF smoothing) are chosen by K-fold CV on the training rows only.

* ``PolynomialSurrogate``: total-degree-p least squares (min-norm when under-determined).
* ``RbfSurrogate``: cubic polyharmonic spline with a linear tail (scipy ``RBFInterpolator``),
  optional smoothing for non-smooth targets.
* ``GpSurrogate``: Gaussian process, constant x Matern-5/2 with ARD length scales + white noise,
  normalised targets, maximum marginal likelihood (scikit-learn). Gives a predictive std.
* ``MlpSurrogate``: small tanh multilayer perceptron (scikit-learn, L-BFGS), standardised targets.

``predict(X, return_std=True)`` returns (mean, std); models without their own uncertainty return
a constant std equal to their training-CV RMSE when one was computed, else zeros.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class _Base:
    name = "base"
    cv_rmse: float | None = None

    def _const_std(self, n):
        return np.full(n, self.cv_rmse if self.cv_rmse is not None else 0.0)


class PolynomialSurrogate(_Base):
    name = "poly"

    def __init__(self, degree: int = 2):
        self.degree = degree

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.features = PolynomialFeatures(self.degree)
        Psi = self.features.fit_transform(self.scaler.transform(X))
        self.coef, *_ = np.linalg.lstsq(Psi, np.asarray(y, float), rcond=None)
        return self

    @property
    def n_terms(self) -> int:
        return len(self.coef)

    def predict(self, X, return_std=False):
        mu = self.features.transform(self.scaler.transform(X)) @ self.coef
        return (mu, self._const_std(len(mu))) if return_std else mu


class RbfSurrogate(_Base):
    name = "rbf"

    def __init__(self, smoothing: float = 0.0):
        self.smoothing = smoothing

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.rbf = RBFInterpolator(self.scaler.transform(X), np.asarray(y, float),
                                   kernel="cubic", degree=1, smoothing=self.smoothing)
        return self

    def predict(self, X, return_std=False):
        mu = self.rbf(self.scaler.transform(np.atleast_2d(X)))
        return (mu, self._const_std(len(mu))) if return_std else mu


class GpSurrogate(_Base):
    name = "gp"

    def __init__(self, n_restarts: int = 2, nu: float = 2.5, seed: int = 0,
                 noise_bounds=(1e-8, 1.0), predict_noise: bool = True):
        self.n_restarts, self.nu, self.seed, self.noise_bounds = n_restarts, nu, seed, noise_bounds
        self.predict_noise = predict_noise  # default of predict(include_noise=...)

    def fit(self, X, y):
        d = np.asarray(X).shape[1]
        self.scaler = StandardScaler().fit(X)
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=self.nu)
                  + WhiteKernel(1e-3, self.noise_bounds))
        self.gp = GaussianProcessRegressor(kernel, normalize_y=True,
                                           n_restarts_optimizer=self.n_restarts,
                                           random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.scaler.transform(X), np.asarray(y, float))
        self._prepare_fast_predict()
        return self

    def _prepare_fast_predict(self):
        """Cache what the predictive mean and variance need, so a batch costs one kernel matrix,
        one product and one triangular solve (scikit-learn's equations, without its overhead)."""
        k = self.gp.kernel_
        self._amp = k.k1.k1.constant_value
        self._ls = np.atleast_1d(k.k1.k2.length_scale)
        self._noise = k.k2.noise_level
        self._Xs = self.gp.X_train_ / self._ls
        self._alpha = self.gp.alpha_.ravel()
        self._L = self.gp.L_  # Cholesky factor of the training kernel matrix
        self._ystd = float(np.atleast_1d(self.gp._y_train_std)[0])
        self._ymean = float(np.atleast_1d(self.gp._y_train_mean)[0])

    @property
    def length_scales(self) -> np.ndarray:
        return self._ls

    @property
    def noise_std(self) -> float:
        """Fitted white-noise std in target units (the irreducible part of the data)."""
        return float(np.sqrt(self._noise) * self._ystd)

    def _matern(self, Xq):
        r = cdist(Xq / self._ls, self._Xs)
        if self.nu == 2.5:
            s = np.sqrt(5.0) * r
            return self._amp * (1.0 + s + s * s / 3.0) * np.exp(-s)
        if self.nu == 1.5:
            s = np.sqrt(3.0) * r
            return self._amp * (1.0 + s) * np.exp(-s)
        raise NotImplementedError("fast path for nu in {1.5, 2.5}")

    def predict(self, X, return_std=False, include_noise=None):
        """Posterior mean and std. ``include_noise`` (default ``self.predict_noise``) adds the
        fitted white noise, giving the std of a new simulation result rather than of the latent
        smooth function; the white noise absorbs what the smooth kernel cannot represent (the
        half-period steps of the delivery time, kinks of the peak where its timing jumps)."""
        include_noise = self.predict_noise if include_noise is None else include_noise
        Xq = self.scaler.transform(np.atleast_2d(X))
        Ks = self._matern(Xq)
        mu = Ks @ self._alpha * self._ystd + self._ymean
        if not return_std:
            return mu
        V = solve_triangular(self._L, Ks.T, lower=True, check_finite=False)  # stable, as sklearn
        var = self._amp - np.einsum("ij,ij->j", V, V)
        var = np.maximum(var, 0.0) + (self._noise if include_noise else 0.0)
        return mu, np.sqrt(var) * self._ystd


class MlpSurrogate(_Base):
    name = "mlp"

    def __init__(self, hidden=(32, 32), alpha: float = 1e-4, seed: int = 0, max_iter: int = 3000):
        self.hidden, self.alpha, self.seed, self.max_iter = hidden, alpha, seed, max_iter

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.scaler = StandardScaler().fit(X)
        self._ym, self._ys = float(y.mean()), float(y.std() or 1.0)
        self.mlp = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                solver="lbfgs", alpha=self.alpha, max_iter=self.max_iter,
                                random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.mlp.fit(self.scaler.transform(X), (y - self._ym) / self._ys)
        return self

    def predict(self, X, return_std=False):
        mu = self.mlp.predict(self.scaler.transform(np.atleast_2d(X))) * self._ys + self._ym
        return (mu, self._const_std(len(mu))) if return_std else mu


class LogTarget(_Base):
    """Fit ``inner`` to log(y) (y > 0). Predicts the back-transformed median exp(mu); the std
    is the delta-method exp(mu) sd_log, enough for the small relative errors of these models."""

    def __init__(self, inner):
        self.inner = inner
        self.name = f"log-{inner.name}"

    def fit(self, X, y):
        y = np.asarray(y, float)
        if np.any(y <= 0):
            raise ValueError("log target needs y > 0")
        self.inner.fit(X, np.log(y))
        return self

    def predict(self, X, return_std=False):
        if not return_std:
            return np.exp(self.inner.predict(X))
        mu, sd = self.inner.predict(X, return_std=True)
        med = np.exp(mu)
        return med, med * sd

    def __getattr__(self, item):  # length_scales, noise_std, degree, ... of the inner model
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)


# ----------------------------------------------------------------------------- selection by CV
def cv_rmse(make, X, y, folds: int = 5, seed: int = 0) -> float:
    """Pooled K-fold CV RMSE on the training rows; ``make()`` builds a fresh model per fold."""
    X, y = np.asarray(X), np.asarray(y, float)
    sq = np.empty(len(y))
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        sq[va] = (y[va] - make().fit(X[tr], y[tr]).predict(X[va])) ** 2
    return float(np.sqrt(sq.mean()))


@dataclass
class Selection:
    best: object
    table: list[dict] = field(default_factory=list)  # one row per candidate setting


def select_polynomial(X, y, degrees=range(1, 6), folds=5, seed=0, tol=0.05) -> Selection:
    """Parsimony rule of Assignment 1: the smallest degree whose CV RMSE is within ``tol`` of
    the best, or below 1e-9 std(y) (treated as exact, where the arg-min is decided by round-off).
    Only the training rows are used."""
    rows = []
    for p in degrees:
        model = PolynomialSurrogate(p).fit(X, y)
        train = float(np.sqrt(np.mean((y - model.predict(X)) ** 2)))
        rows.append({"degree": p, "n_terms": model.n_terms, "train_rmse": train,
                     "cv_rmse": cv_rmse(lambda p=p: PolynomialSurrogate(p), X, y, folds, seed)})
    threshold = max((1 + tol) * min(r["cv_rmse"] for r in rows), 1e-9 * float(np.std(y)))
    p = min(r["degree"] for r in rows if r["cv_rmse"] <= threshold)
    best = PolynomialSurrogate(p).fit(X, y)
    best.cv_rmse = next(r["cv_rmse"] for r in rows if r["degree"] == p)
    return Selection(best, rows)


def select_rbf(X, y, smoothings=(0.0, 1e-3, 1e-2, 1e-1, 1.0), folds=5, seed=0) -> Selection:
    rows = [{"smoothing": s, "cv_rmse": cv_rmse(lambda s=s: RbfSurrogate(s), X, y, folds, seed)}
            for s in smoothings]
    s = min(rows, key=lambda r: r["cv_rmse"])["smoothing"]
    best = RbfSurrogate(s).fit(X, y)
    best.cv_rmse = min(r["cv_rmse"] for r in rows)
    return Selection(best, rows)


def select_mlp(X, y, alphas=(1e-4, 1e-2, 1e-1, 1.0), hidden=(32, 32), folds=5, seed=0,
               cv_std=True) -> Selection:
    rows = [{"alpha": a, "cv_rmse": cv_rmse(lambda a=a: MlpSurrogate(hidden, a, seed), X, y,
                                            folds, seed)} for a in alphas]
    a = min(rows, key=lambda r: r["cv_rmse"])["alpha"]
    best = MlpSurrogate(hidden, a, seed).fit(X, y)
    if cv_std:
        best.cv_rmse = min(r["cv_rmse"] for r in rows)
    return Selection(best, rows)


def select_gp_target(X, y, folds=3, seed=0, n_restarts=0) -> Selection:
    """Identity or log target for the GP, by training-only CV (errors in the original units)."""
    rows = [{"target": "identity", "cv_rmse": cv_rmse(lambda: GpSurrogate(n_restarts, seed=seed),
                                                      X, y, folds, seed)}]
    if np.all(np.asarray(y) > 0):
        rows.append({"target": "log", "cv_rmse": cv_rmse(
            lambda: LogTarget(GpSurrogate(n_restarts, seed=seed)), X, y, folds, seed)})
    return Selection(min(rows, key=lambda r: r["cv_rmse"])["target"], rows)
