"""Simulate several stocks together, keeping the way they move with each other."""
import numpy as np


def simulate(prices, weights, days, paths, rng):
    """Value of 1 unit invested (buy and hold). Shape: (paths, days + 1)."""
    w = np.asarray(weights, dtype=float)
    if len(w) != prices.shape[1] or (w < 0).any() or w.sum() == 0:
        raise ValueError("give one non-negative weight per stock")
    w = w / w.sum()
    r = np.diff(np.log(np.asarray(prices)), axis=0)
    mean, cov = r.mean(axis=0), np.atleast_2d(np.cov(r, rowvar=False))
    chol = np.linalg.cholesky(cov)  # turns independent noise into correlated noise
    growth = np.zeros((paths, len(w)))
    values = np.ones((paths, days + 1))
    for t in range(1, days + 1):
        growth += mean + rng.standard_normal((paths, len(w))) @ chol.T
        values[:, t] = np.exp(growth) @ w
    return values
