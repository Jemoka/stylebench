"""Estimate within-function Bradley–Terry utilities from decisive reviewer votes."""

import numpy as np


def logistic(value):
    """Compute a stable logistic probability."""
    return np.exp(-np.logaddexp(0.0, -value))


def fit_utilities(keys, history):
    """Return Gaussian-prior MAP utilities, their Laplace covariance and directed vote counts."""
    index = {key: i for i, key in enumerate(keys)}
    size = len(keys)
    counts = np.zeros((size, size))
    for winner, loser in history:
        if winner in index and loser in index:
            counts[index[winner], index[loser]] += 1
    precision = np.eye(size) / 1.5**2
    utility = np.zeros(size)
    for _ in range(100):
        probability = logistic(utility[:, None] - utility)
        information = (counts + counts.T) * probability * (1 - probability)
        hessian = precision + np.diag(information.sum(axis=1)) - information
        residual = counts - (counts + counts.T) * probability
        step = np.linalg.solve(hessian, residual.sum(axis=1) - precision @ utility)
        if np.max(abs(step)) < 1e-8:
            break
        utility += step / max(1, np.max(abs(step)) / 2)
    covariance = np.linalg.inv(hessian)
    return utility, covariance, counts
