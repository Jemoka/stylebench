"""Fit a convex combination of immutable forecasts against weighted pairwise order accuracy."""
from itertools import combinations_with_replacement

import numpy as np


class OrderMixture:
    def __init__(self, denominator=8, correction_penalty=0.):
        if denominator < 1 or correction_penalty < 0:
            raise ValueError("The grid denominator must be positive and the penalty nonnegative")
        self.denominator = denominator
        self.correction_penalty = correction_penalty

    def fit(self, winners, losers, sample_weight):
        winners = np.asarray(winners, dtype=float)
        losers = np.asarray(losers, dtype=float)
        weight = np.asarray(sample_weight, dtype=float)
        if (winners.ndim != 2 or winners.shape != losers.shape or not winners.shape[1]
                or weight.shape != (len(winners),) or not np.isfinite(winners).all()
                or not np.isfinite(losers).all() or not np.isfinite(weight).all()
                or np.any(weight < 0) or weight.sum() <= 0):
            raise ValueError("Expected finite paired forecasts with positive total sample weight")
        weight = weight / weight.sum()
        best = None
        for members in combinations_with_replacement(range(winners.shape[1]), self.denominator):
            counts = np.bincount(members, minlength=winners.shape[1])
            mix = counts / self.denominator
            margin = winners @ mix - losers @ mix
            accuracy = weight @ ((margin > 0) + .5 * (margin == 0))
            objective = accuracy - self.correction_penalty * (1 - mix[0]) ** 2
            prefer_history = counts[0] if self.correction_penalty else self.denominator
            key = round(float(objective), 14), prefer_history, -np.count_nonzero(counts), tuple(counts)
            if best is None or key > best:
                self.weights = mix
                best = key
        return self

    def __call__(self, forecasts):
        return np.asarray(forecasts) @ self.weights
