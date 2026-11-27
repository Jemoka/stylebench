"""Compose named featurization engines for individual hunks and batches."""

from collections.abc import Iterable, Iterator
from itertools import batched

from stylebench.analysis.featurize.base import FeaturizationEngine
from stylebench.ast import Hunk


class Featurizer:
    """Evaluate engines in the order supplied at construction."""

    def __init__(self, *features: FeaturizationEngine[object]) -> None:
        names = [engine.NAME for engine in features]
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique")
        self._features = features

    def __call__(self, hunk: Hunk) -> dict[str, object]:
        """Compute a mapping from engine names to feature values."""
        return {engine.NAME: engine(hunk) for engine in self._features}

    def batch(self, hunks: Iterable[Hunk]) -> list[dict[str, object]]:
        """Compute one feature mapping per hunk in input order."""
        return [self(hunk) for hunk in hunks]

    def iter_batches(self, hunks: Iterable[Hunk], batch_size: int) -> Iterator[list[dict[str, object]]]:
        """Yield bounded batches in input order, including a partial final batch."""
        for group in batched(hunks, batch_size):
            yield self.batch(group)
