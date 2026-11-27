"""Contract for a named feature computed from a pinned hunk."""

from abc import ABC, abstractmethod
from typing import ClassVar

from stylebench.ast import Hunk


class FeaturizationEngine[Feature](ABC):
    """A callable that computes one named feature from a hunk."""

    NAME: ClassVar[str] = ""

    def __init__(self) -> None:
        if not isinstance(self.NAME, str) or not self.NAME.strip():
            raise ValueError("A featurization engine needs a nonempty NAME")

    @abstractmethod
    def __call__(self, hunk: Hunk) -> Feature:
        """Compute the feature at the revision pinned by hunk."""
        raise NotImplementedError
