"""Design of experiments: Latin hypercube vs random sampling, judged by the maximin distance.

As in Assignment 1, designs are made in the unit cube and mapped linearly to the physical box, so
their space-filling quality can be compared independently of the units. A maximin LHS is the best
of ``n_candidates`` independent LHS draws under phi_min = min_{i != k} ||u_i - u_k||; screening
candidates costs no simulations.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def random_design(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    return rng.random((n, d))


def lhs_design(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    return qmc.LatinHypercube(d=d, seed=rng).random(n)


def min_pairwise_distance(U: np.ndarray) -> float:
    return float(pdist(U).min())


def maximin_lhs(n: int, d: int, rng: np.random.Generator, n_candidates: int = 50) -> np.ndarray:
    best, best_phi = None, -np.inf
    for _ in range(n_candidates):
        U = lhs_design(n, d, rng)
        phi = min_pairwise_distance(U)
        if phi > best_phi:
            best, best_phi = U, phi
    return best


def is_latin(U: np.ndarray) -> bool:
    """True if every column has exactly one point in each of the n equal bins."""
    n = len(U)
    bins = np.floor(np.clip(U, 0, 1 - 1e-12) * n).astype(int)
    return all(len(np.unique(bins[:, j])) == n for j in range(U.shape[1]))


def compare_designs(n: int, d: int, n_realizations: int, rng: np.random.Generator) -> dict:
    """phi_min of independent random and LHS designs of the same size (unit cube)."""
    rand = np.array([min_pairwise_distance(random_design(n, d, rng)) for _ in range(n_realizations)])
    lhs = np.array([min_pairwise_distance(lhs_design(n, d, rng)) for _ in range(n_realizations)])
    return {"random": rand, "lhs": lhs}


def scale(U: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + U * (hi - lo)
