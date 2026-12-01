"""Estimate a completed-lifetime distribution for the population from which pairs are drawn."""
import numpy as np


class ComparisonPopulation:
    """Shrink empirical distributions in small exposure groups toward the fitted pooled distribution."""

    def __init__(self, prior_versions=64.):
        self.prior_versions = prior_versions

    def fit(self, lifetimes, weights, groups):
        t = np.asarray(lifetimes, dtype=int)
        w = np.asarray(weights, dtype=float)
        groups = np.asarray(groups)
        if t.ndim != 1 or t.shape != w.shape or groups.shape != t.shape:
            raise ValueError("Training columns must describe the same versions")
        if np.any(t < 3) or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
            raise ValueError("Expected qualified lifetimes and nonnegative sampling weights")
        positive = np.flatnonzero(w > 0)
        take = positive[np.argsort(t[positive], kind="stable")]
        t, w, groups = t[take], w[take], groups[take]
        self.distributions = {}
        selections = [(None, np.ones(len(t), dtype=bool))]
        selections.extend((group, groups == group) for group in np.unique(groups))
        for group, mask in selections:
            mass = w[mask]
            effective = float(mass.sum() ** 2 / (mass @ mass))
            cumulative = np.r_[0., np.cumsum(mass)]
            self.distributions[group] = t[mask], cumulative / cumulative[-1], effective
        return self

    def tails(self, thresholds, group=None):
        durations, cdf, effective = self.distributions[group]
        left = cdf[np.searchsorted(durations, thresholds, side="left")]
        right = 1 - cdf[np.searchsorted(durations, thresholds, side="right")]
        return np.column_stack((left, right)), effective

    def probability_longer(self, thresholds, groups=None):
        thresholds = np.asarray(thresholds, dtype=int)
        tails, n = self.tails(thresholds)
        if groups is not None:
            groups = np.asarray(groups)
            if groups.shape != thresholds.shape:
                raise ValueError("Expected one exposure group per comparison")
            for group in np.unique(groups):
                if group not in self.distributions:
                    continue
                mask = groups == group
                local, effective = self.tails(thresholds[mask], group)
                share = effective / (effective + self.prior_versions)
                tails[mask] += share * (local - tails[mask])
        return (tails[:, 1] + .5 / n) / (tails.sum(axis=1) + 1 / n)
