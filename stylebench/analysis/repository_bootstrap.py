"""Paired confidence intervals for file means from several repositories."""
import numpy as np


class RepositoryBootstrap:
    """Give each repository equal weight and each file equal weight within it."""

    def __init__(self, draws=10_000, seed=31):
        if draws < 1:
            raise ValueError("Expected at least one bootstrap draw")
        self.draws = draws
        self.seed = seed

    def __call__(self, file_means, *, resample_repositories=True):
        """Summarize columns paired on files. One array of files × metrics per repo."""
        data = [np.asarray(rows, dtype=float) for rows in file_means]
        if not data or any(x.ndim != 2 or not len(x) or not np.isfinite(x).all() for x in data):
            raise ValueError("Expected nonempty, finite file-by-metric arrays")
        if any(x.shape[1] != data[0].shape[1] for x in data):
            raise ValueError("All repositories must supply the same metrics")
        rng = np.random.default_rng(self.seed)
        n = len(data)
        if resample_repositories:
            members = rng.integers(n, size=(self.draws, n))
        else:
            members = np.broadcast_to(np.arange(n), (self.draws, n))
        samples = np.zeros((self.draws, data[0].shape[1]))
        for i, rows in enumerate(data):
            # The same repository may occur twice in one draw. Give each occurrence
            # an independent draw of files, paired across all its metric columns.
            draws = np.where(members == i)[0]
            files = rng.integers(len(rows), size=(len(draws), len(rows)))
            np.add.at(samples, draws, rows[files].mean(axis=1))
        means = np.mean([x.mean(axis=0) for x in data], axis=0)
        low, high = np.quantile(samples / n, [.025, .975], axis=0)
        return np.stack((means, low, high), axis=1)
