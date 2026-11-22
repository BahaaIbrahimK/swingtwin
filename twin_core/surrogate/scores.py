"""Validation metrics of Assignment 1 (Eqs. metrics1-2): RMSE, MAE, R^2, MaxAE and NRMSE, plus
the mean-of-training baseline every surrogate has to beat."""

from __future__ import annotations

import numpy as np


def regression_scores(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    rng = float(y.max() - y.min())
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(e**2)))
    return {
        "rmse": rmse,
        "mae": float(np.mean(np.abs(e))),
        "r2": 1.0 - float(np.sum(e**2)) / ss_tot if ss_tot > 0 else float("nan"),
        "maxae": float(np.max(np.abs(e))),
        "nrmse": rmse / rng if rng > 0 else float("nan"),
        "n": int(len(y)),
    }


def baseline_scores(y_train, y_test) -> dict:
    """Scores of predicting mean(y_train) everywhere."""
    return regression_scores(y_test, np.full(len(y_test), float(np.mean(y_train))))


def coverage(y, mu, sd, k: float = 2.0) -> float:
    """Fraction of points with |y - mu| <= k sd."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(mu)) <= k * np.asarray(sd)))
