"""Forecast a lifetime from completed edits of other functions with similar code and caller activity."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize, StandardScaler


class AnalogueClock:
    """Estimate strict-order probabilities from an empirical prior and other functions' transitions."""

    def __init__(self, dimensions=64, neighbors=48):
        self.dimensions = dimensions
        self.neighbors = neighbors

    def project(self, embedding):
        return normalize(self.pca.transform(embedding).astype(np.float32))

    def descriptors(self, current, previous, metadata, include_change):
        current = self.project(current)
        meta = np.clip(self.scaler.transform(metadata), -4, 4) / np.sqrt(metadata.shape[1])
        parts = [current, .65 * meta]
        if include_change:
            difference = normalize(current - self.project(previous))
            parts.append(.8 * difference)
        return np.column_stack(parts).astype(np.float32)

    def fit(self, current, previous, metadata, sites, lifetime, pooled):
        if not len(lifetime) or len({len(v) for v in (current, previous, metadata, sites, lifetime)}) != 1:
            raise ValueError("Expected one source transition per completed version")
        self.pca = PCA(n_components=min(self.dimensions, current.shape[1], len(current)),
                       svd_solver="randomized", random_state=31).fit(current)
        self.scaler = StandardScaler().fit(metadata)
        self.library = {change: self.descriptors(current, previous, metadata, change) for change in (False, True)}
        self.sites = np.asarray(sites)
        self.lifetime = np.asarray(lifetime, dtype=int)
        self.pooled = np.sort(np.asarray(pooled, dtype=int))
        if not len(self.pooled) or np.any(self.pooled < 3) or np.any(self.lifetime < 3):
            raise ValueError("The lifetime law requires completed versions that reached three caller changes")
        return self

    def probability_longer(self, current, previous, metadata, sites, thresholds, include_change):
        library = self.library[include_change]
        query = self.descriptors(current, previous, metadata, include_change)
        square = np.maximum(0., (query ** 2).sum(1)[:, None] + (library ** 2).sum(1) - 2 * query @ library.T)
        # Every neighbor must come from a different function, also when measuring training performance.
        square[np.asarray(sites)[:, None] == self.sites] = np.inf
        k = min(self.neighbors, len(library))
        near = np.argpartition(square, k - 1, axis=1)[:, :k]
        distance = np.take_along_axis(square, near, axis=1)
        nearest = distance.min(1, keepdims=True)
        weights = np.exp(-2 * (distance - np.where(np.isfinite(nearest), nearest, 0)))
        duration = self.lifetime[near]
        thresholds = np.asarray(thresholds, dtype=int)
        n = len(self.pooled)
        lower = np.searchsorted(self.pooled, thresholds, "left") / n
        higher = 1 - np.searchsorted(self.pooled, thresholds, "right") / n
        # Give the pooled curve the weight of 24 completed versions and condition on unequal counts last.
        wins = 24 * higher + (weights * (duration > thresholds[:, None])).sum(axis=1)
        losses = 24 * lower + (weights * (duration < thresholds[:, None])).sum(axis=1)
        return (wins + 12 / n) / (wins + losses + 24 / n)
