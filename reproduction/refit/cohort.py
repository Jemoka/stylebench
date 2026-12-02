"""Chronological predecessor graphs and immutable Bradley–Terry score placement."""

from pathlib import Path

import numpy as np


class Cohort:
    """A repository trajectory containing every fitted/scored version and its ancestors."""

    def __init__(self, directory):
        self.directory = Path(directory)
        with np.load(self.directory / "history.npz") as history:
            self.index, self.dates, self.year, self.offsets, self.older, self.counts = (
                history[k]
                for k in ("index", "dates", "year", "offsets", "older", "counts")
            )
        blocks = []
        for shard in sorted(self.directory.glob("features-*.npz")):
            with np.load(shard) as archive:
                blocks.append(archive["features"])
        self.x = np.concatenate(blocks)
        self.now = np.repeat(np.arange(len(self.index)), np.diff(self.offsets))
        if self.x.shape != (len(self.index), 1125) or np.any(self.older >= self.now):
            raise ValueError(
                f"Invalid feature dimensions or non-prospective history in {directory}"
            )

    def labels(self, filename):
        """Read year-end observations in their original fitting order."""
        with np.load(self.directory / filename) as source:
            return tuple(source[k] for k in ("ids", "ticks", "event"))

    def issue(self, probabilities):
        """Insert each new utility where it agrees with the most expected earlier comparisons."""
        if (
            probabilities.shape != self.now.shape
            or not np.isfinite(probabilities).all()
        ):
            raise ValueError(
                "Each known predecessor needs a finite comparison probability"
            )
        utility = np.zeros(len(self.index))
        for i in np.flatnonzero(np.diff(self.offsets)):
            edges = slice(self.offsets[i], self.offsets[i + 1])
            previous = utility[self.older[edges]]
            order = np.argsort(previous, kind="stable")
            scores = previous[order]
            cuts = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(scores)]
            positions = np.r_[
                scores[0] - 1, (scores[:-1] + scores[1:]) / 2, scores[-1] + 1
            ][cuts]
            agreement = np.r_[0, np.cumsum(2 * probabilities[edges][order] - 1)][cuts]
            utility[i] = positions[np.argmax(agreement - 0.01 * positions**2)]
        return utility
