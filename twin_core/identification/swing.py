"""Effective cable length and swing damping by the prediction-error method (PEM).

For each horizontal axis the small-angle pendulum of ``models/pendulum.SwingModel`` is driven by
the measured tilt (attitude estimate) and predicts the measured body specific force
(``acc.x``/``acc.y``). A Kalman filter turns the model into one-step-ahead predictions; the
parameters (L, b, output biases, process and measurement noise) maximise the Gaussian
likelihood of the innovations. The uncertainty is the inverse Hessian of the negative
log-likelihood. An RTS smoother then reconstructs the hidden swing angle with its sigma.

This works with any excitation (commanded nudges or the ambient swing caused by position-
estimate noise), because the drone motion that drives the pendulum is measured, not assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from twin_core.models.params import GRAVITY
from twin_core.models.pendulum import SwingModel, discretize
from twin_core.sensors.log_schema import merge_blocks, to_si

AXES = ("x", "y")


# ------------------------------------------------------------------ data
@dataclass
class SwingData:
    t: np.ndarray  # s, Crazyflie clock
    tilt: dict  # axis -> thrust-direction tilt (rad), positive toward +axis
    vel: dict  # axis -> world velocity estimate (m/s)
    y: dict  # axis -> measured body specific force (m/s^2)
    dt: float


def tilt_from_quaternion(qx, qy, qz, qw):
    """Tilt of the thrust axis toward +x and toward +y (rad), from body-to-world quaternions."""
    tx = 2.0 * (qx * qz + qw * qy)
    ty = 2.0 * (qy * qz - qw * qx)
    tz = 1.0 - 2.0 * (qx * qx + qy * qy)
    return np.arctan2(tx, tz), np.arctan2(ty, tz)


def prepare_swing_data(logs: dict, window: tuple[float, float], rate_hz: float = 100.0) -> SwingData:
    merged = merge_blocks({b: to_si(b, logs[b]) for b in ("imu", "att", "kin")}, rate_hz)
    merged = merged[(merged.index >= window[0]) & (merged.index < window[1])]
    tilt_x, tilt_y = tilt_from_quaternion(merged.qx.to_numpy(), merged.qy.to_numpy(),
                                          merged.qz.to_numpy(), merged.qw.to_numpy())
    return SwingData(
        t=merged.index.to_numpy(),
        tilt={"x": tilt_x, "y": tilt_y},
        vel={"x": merged.vx.to_numpy(), "y": merged.vy.to_numpy()},
        y={"x": merged.f_bx.to_numpy(), "y": merged.f_by.to_numpy()},
        dt=1.0 / rate_hz,
    )


# ------------------------------------------------------------------ Kalman filter
@dataclass
class FilterOutput:
    nll: float
    innovations: np.ndarray  # normalised innovations nu / sqrt(S)
    x_pred: np.ndarray
    P_pred: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray


def kalman_filter(model: SwingModel, tilt, vel, y, bias, q, r, dt,
                  x0=None, P0=None, store=False) -> FilterOutput:
    """Linear KF for one axis. Inputs are held constant over each sample (ZOH).

    Missing samples (NaN, e.g. a dropped radio packet) are handled as on a real link: a missing
    measurement skips the update (predict only), and a missing input holds the last valid value,
    so one lost packet never propagates NaN into the rest of the flight."""
    A, B, C, D = model.state_space()
    Phi, Gam = discretize(A, B, dt)
    p00, p01, p10, p11 = Phi.ravel()
    g0t, g0v, _ = Gam[0]
    g1t, g1v, _ = Gam[1]
    c0 = C[0, 0]
    d_tilt, d_vel = D[0, 0], D[0, 1]
    q00, q01, q11 = q * dt**3 / 3.0, q * dt**2 / 2.0, q * dt
    n = len(y)
    finite_t = [v for v in tilt if math.isfinite(v)]
    finite_v = [v for v in vel if math.isfinite(v)]
    last_t = finite_t[0] if finite_t else 0.0  # held input while a packet is missing
    last_v = finite_v[0] if finite_v else 0.0
    if x0 is None:
        ok0 = math.isfinite(y[0]) and math.isfinite(tilt[0]) and math.isfinite(vel[0])
        th0 = (y[0] - bias - d_vel * vel[0]) / c0 - tilt[0] if ok0 else 0.0
        x0 = (th0, 0.0)
    a, w = float(x0[0]), float(x0[1])
    if P0 is None:
        P0 = ((0.1**2, 0.0), (0.0, 1.0**2))
    P_a, P_aw, P_w = P0[0][0], P0[0][1], P0[1][1]
    nll = 0.0
    nu_norm = np.full(n, np.nan)
    if store:
        xp, Pp, xf, Pf = (np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 2)),
                          np.zeros((n, 2, 2)))
    log2pi = math.log(2.0 * math.pi)
    for k in range(n):
        if k > 0:  # predict with the previous input (last valid value if that sample is missing)
            tk, vk = tilt[k - 1], vel[k - 1]
            if math.isfinite(tk):
                last_t = tk
            else:
                tk = last_t
            if math.isfinite(vk):
                last_v = vk
            else:
                vk = last_v
            a, w = (p00 * a + p01 * w + g0t * tk + g0v * vk,
                    p10 * a + p11 * w + g1t * tk + g1v * vk)
            m00 = p00 * P_a + p01 * P_aw
            m01 = p00 * P_aw + p01 * P_w
            m10 = p10 * P_a + p11 * P_aw
            m11 = p10 * P_aw + p11 * P_w
            P_a = m00 * p00 + m01 * p01 + q00
            P_aw = m00 * p10 + m01 * p11 + q01
            P_w = m10 * p10 + m11 * p11 + q11
        if store:
            xp[k] = (a, w)
            Pp[k] = ((P_a, P_aw), (P_aw, P_w))
        yk = y[k]
        if math.isfinite(yk) and math.isfinite(tilt[k]) and math.isfinite(vel[k]):
            nu = yk - (c0 * a + d_tilt * tilt[k] + d_vel * vel[k] + bias)
            S = c0 * c0 * P_a + r
            k0, k1 = P_a * c0 / S, P_aw * c0 / S
            a, w = a + k0 * nu, w + k1 * nu
            P_a, P_aw, P_w = ((1 - k0 * c0) * P_a, (1 - k0 * c0) * P_aw, P_w - k1 * c0 * P_aw)
            nll += 0.5 * (log2pi + math.log(S) + nu * nu / S)
            nu_norm[k] = nu / math.sqrt(S)
        if store:
            xf[k] = (a, w)
            Pf[k] = ((P_a, P_aw), (P_aw, P_w))
    if not store:
        return FilterOutput(nll, nu_norm, None, None, None, None)
    return FilterOutput(nll, nu_norm, xp, Pp, xf, Pf)


def rts_smoother(model: SwingModel, out: FilterOutput, dt: float):
    """Rauch-Tung-Striebel smoother: smoothed states and covariances."""
    A, B, _, _ = model.state_space()
    Phi, _ = discretize(A, B, dt)
    n = len(out.x_filt)
    xs, Ps = out.x_filt.copy(), out.P_filt.copy()
    for k in range(n - 2, -1, -1):
        G = out.P_filt[k] @ Phi.T @ np.linalg.inv(out.P_pred[k + 1])
        xs[k] = out.x_filt[k] + G @ (xs[k + 1] - out.x_pred[k + 1])
        Ps[k] = out.P_filt[k] + G @ (Ps[k + 1] - out.P_pred[k + 1]) @ G.T
    return xs, Ps


# ------------------------------------------------------------------ maximum likelihood
PARAM_NAMES = ["log_L", "log_b", "bias_x", "bias_y", "log_q", "log_r"]


@dataclass
class SwingEstimate:
    length: float  # m
    length_std: float
    damping: float  # 1/s
    damping_std: float
    natural_frequency: float  # rad/s, sqrt(g (1 + mu) / L)
    natural_frequency_std: float
    mass_ratio: float
    biases: dict
    process_noise: float
    measurement_noise_std: float  # m/s^2
    nll: float
    n_samples: int
    whiteness_lag1: dict  # lag-1 autocorrelation of normalised innovations per axis
    variance_inflation: float  # (1+rho)/(1-rho) correction for AR(1)-correlated innovations
    covariance: np.ndarray = field(repr=False)

    def length_interval(self, z: float = 1.96):
        """Interval for L computed in log space (L > 0)."""
        s = self.length_std / self.length
        return self.length * math.exp(-z * s), self.length * math.exp(z * s)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "covariance"}
        d["length_interval_95"] = self.length_interval()
        return d


class SwingIdentifier:
    def __init__(self, mass_ratio: float, drag_over_mass: dict | None = None,
                 axes=AXES, gravity: float = GRAVITY):
        self.mu = mass_ratio
        self.dm = drag_over_mass or {"x": 0.0, "y": 0.0}
        self.axes = axes
        self.g = gravity

    def _model(self, L, b, axis):
        return SwingModel(L, b, self.mu, self.dm[axis], self.g)

    def nll(self, z: np.ndarray, data: SwingData) -> float:
        L, b = math.exp(z[0]), math.exp(z[1])
        q, r = math.exp(z[4]), math.exp(z[5])
        total = 0.0
        for i, ax in enumerate(self.axes):
            out = kalman_filter(self._model(L, b, ax), data.tilt[ax], data.vel[ax], data.y[ax],
                                z[2 + i], q, r, data.dt)
            total += out.nll
        return total

    def initial_guess(self, data: SwingData, lengths=np.geomspace(0.08, 1.0, 25)) -> np.ndarray:
        """Biases from the means, noise from the data, L from a coarse likelihood grid."""
        biases = []
        for ax in AXES:
            yv, tv = data.y[ax], data.tilt[ax]
            ok = np.isfinite(yv) & np.isfinite(tv)
            biases.append(float(np.mean(yv[ok] - self.mu * self.g * tv[ok])) if ok.any() else 0.0)
        r0 = float(np.nanvar(data.y["x"])) * 0.5 + 1e-6
        z = np.array([0.0, math.log(0.1), biases[0], biases[1], math.log(1.0), math.log(r0)])
        scores = []
        for L in lengths:
            z[0] = math.log(L)
            scores.append(self.nll(z, data))
        z[0] = math.log(lengths[int(np.argmin(scores))])
        return z

    def fit(self, data: SwingData) -> SwingEstimate:
        z0 = self.initial_guess(data)
        bounds = [(math.log(0.03), math.log(3.0)), (math.log(1e-4), math.log(20.0)),
                  (-5.0, 5.0), (-5.0, 5.0), (math.log(1e-6), math.log(1e4)),
                  (math.log(1e-8), math.log(1e2))]
        res = minimize(self.nll, z0, args=(data,), method="L-BFGS-B", bounds=bounds)
        z = res.x
        L, b = math.exp(z[0]), math.exp(z[1])
        whiteness = {}
        for i, ax in enumerate(self.axes):
            out = kalman_filter(self._model(L, b, ax), data.tilt[ax], data.vel[ax], data.y[ax],
                                z[2 + i], math.exp(z[4]), math.exp(z[5]), data.dt)
            e = out.innovations[np.isfinite(out.innovations)]
            whiteness[ax] = float(np.corrcoef(e[:-1], e[1:])[0, 1])
        # The firmware's 30 Hz accelerometer filter makes the 100 Hz measurement noise
        # correlated, so the white-noise likelihood is overconfident. Correct the covariance
        # with the AR(1) variance-inflation factor estimated from the innovations.
        rho = float(np.clip(np.mean(list(whiteness.values())), 0.0, 0.9))
        inflation = (1.0 + rho) / (1.0 - rho)
        cov = np.linalg.pinv(self._hessian(z, data)) * inflation
        sL, sb = L * math.sqrt(max(cov[0, 0], 0.0)), b * math.sqrt(max(cov[1, 1], 0.0))
        wn = math.sqrt(self.g * (1 + self.mu) / L)
        return SwingEstimate(
            length=L, length_std=sL, damping=b, damping_std=sb, natural_frequency=wn,
            natural_frequency_std=0.5 * wn * sL / L, mass_ratio=self.mu,
            biases={ax: float(z[2 + i]) for i, ax in enumerate(self.axes)},
            process_noise=math.exp(z[4]), measurement_noise_std=math.exp(0.5 * z[5]),
            nll=float(res.fun), n_samples=int(sum(np.isfinite(data.y[a]).sum() for a in self.axes)),
            whiteness_lag1=whiteness, variance_inflation=inflation, covariance=cov)

    def _hessian(self, z, data, h=1e-3):
        n = len(z)
        H = np.zeros((n, n))
        f0 = self.nll(z, data)
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    zp, zm = z.copy(), z.copy()
                    zp[i] += h
                    zm[i] -= h
                    H[i, i] = (self.nll(zp, data) - 2 * f0 + self.nll(zm, data)) / h**2
                else:
                    zpp, zpm, zmp, zmm = (z.copy() for _ in range(4))
                    zpp[[i, j]] += (h, h)
                    zpm[[i, j]] += (h, -h)
                    zmp[[i, j]] += (-h, h)
                    zmm[[i, j]] += (-h, -h)
                    H[i, j] = H[j, i] = (self.nll(zpp, data) - self.nll(zpm, data)
                                         - self.nll(zmp, data) + self.nll(zmm, data)) / (4 * h * h)
        return H

    def reconstruct(self, data: SwingData, est: SwingEstimate) -> pd.DataFrame:
        """Smoothed swing angles (rad) and their 1-sigma, per axis, on the data time grid."""
        cols = {}
        for ax in self.axes:
            model = self._model(est.length, est.damping, ax)
            out = kalman_filter(model, data.tilt[ax], data.vel[ax], data.y[ax], est.biases[ax],
                                est.process_noise, est.measurement_noise_std**2, data.dt,
                                store=True)
            xs, Ps = rts_smoother(model, out, data.dt)
            cols[f"theta_{ax}"] = xs[:, 0]
            cols[f"theta_{ax}_std"] = np.sqrt(np.maximum(Ps[:, 0, 0], 0.0) * est.variance_inflation)
        return pd.DataFrame(cols, index=pd.Index(data.t, name="t"))
