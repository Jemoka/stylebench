"""Issue a prospective score relative to earlier versions whose lifetimes are observable."""
from collections import defaultdict, deque

import numpy as np


class HistoricalOrder:
    """Keep a fixed score per active function and retain completed, comparable versions.

    The supplied log lifetimes describe the population used for fitting. A caller
    must deliver edits and forecasts in commit order, closing the prior version
    before asking for a new score at that commit.
    """

    def __init__(self, log_lifetimes, window=32, penalty=.01, placement="accuracy"):
        self.life = np.sort(np.asarray(log_lifetimes, dtype=float))
        if self.life.ndim != 1 or not len(self.life) or not np.isfinite(self.life).all():
            raise ValueError("Expected a finite nonempty sample of log lifetimes")
        if window < 1 or penalty < 0 or placement not in {"accuracy", "likelihood"}:
            raise ValueError("Invalid window, penalty, or placement")
        self.past = defaultdict(lambda: deque(maxlen=window))
        self.current = {}
        self.penalty = penalty
        self.placement = placement

    def observe(self, site, birth, ticks, revised):
        """Close an existing forecast and retain its observed duration after a revision."""
        prior = self.current.get(site)
        if prior is None:
            return
        issued, value, callers = prior
        if issued != birth or ticks < 0:
            raise ValueError("The completed version must match the outstanding forecast")
        if revised and callers and ticks >= 3:
            self.past[site].append((value, ticks))
        del self.current[site]

    def issue(self, site, birth, shift=0., callers=True):
        """Issue one utility at entry, given the prospective shift in log lifetime."""
        if site in self.current:
            raise ValueError("A forecast for this function is already outstanding")
        if not np.isfinite(shift):
            raise ValueError("The predicted shift must be finite")
        value = shift
        if self.past[site]:
            previous, ticks = np.array(self.past[site]).T
            thresholds = np.log(ticks) - shift
            shorter = np.searchsorted(self.life, thresholds - 1e-7)
            longer = len(self.life) - np.searchsorted(self.life, thresholds + 1e-7)
            probability = (longer + .5) / (longer + shorter + 1)
            if self.placement == "accuracy":
                value = self._place_by_accuracy(previous, probability, shift)
            else:
                value = self._place_by_likelihood(previous, probability, shift)
        self.current[site] = (birth, float(value), bool(callers))
        return float(value)

    def _place_by_accuracy(self, previous, longer, shift):
        order = np.argsort(previous, kind="stable")
        previous = previous[order]
        gains = 2 * longer[order] - 1
        boundaries = np.r_[0, np.flatnonzero(np.diff(previous)) + 1, len(previous)]
        midpoints = (previous[:-1] + previous[1:]) / 2
        positions = np.r_[previous[0] - 1, midpoints, previous[-1] + 1][boundaries]
        reward = np.r_[0, np.cumsum(gains)][boundaries] - self.penalty * (positions - shift)**2
        return positions[np.argmax(reward)]

    def _place_by_likelihood(self, previous, longer, shift):
        lower = min(shift, previous.min()) - 12
        upper = max(shift, previous.max()) + 12
        for _ in range(22):
            mid = (lower + upper) / 2
            probability = np.exp(-np.logaddexp(0., previous - mid))
            derivative = np.sum(probability - longer) + self.penalty * (mid - shift)
            if derivative > 0:
                upper = mid
            else:
                lower = mid
        return (lower + upper) / 2
