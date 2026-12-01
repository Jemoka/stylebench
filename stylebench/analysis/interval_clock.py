"""Fit a discrete baseline hazard and expose weighted observations for contextual corrections."""
import numpy as np


class IntervalClock:
    """Each interval has one revision probability per survived caller-changing commit."""

    def __init__(self, starts=(3, 4, 5, 6, 7, 9, 12, 16, 24, 40, 64, 100, 160)):
        self.starts = np.asarray(starts, dtype=int)
        if self.starts.ndim != 1 or not len(self.starts) or np.any(np.diff(self.starts) <= 0):
            raise ValueError("Caller-count intervals must have increasing integer starts")

    def observations(self, ticks, revised):
        """Return each version's bin, number of at-risk steps and fraction ending in revision."""
        ticks = np.asarray(ticks, dtype=int)
        revised = np.asarray(revised, dtype=bool)
        if ticks.ndim != 1 or revised.shape != ticks.shape or np.any(ticks < self.starts[0]):
            raise ValueError("Every version needs an aligned termination flag and an eligible count")
        end = ticks + revised
        widths = np.diff(self.starts, append=max(end.max(initial=0), self.starts[-1]))
        exposure = np.clip(end[:, None] - self.starts, 0, widths)
        row, interval = np.nonzero(exposure)
        steps = exposure[row, interval]
        death_bin = np.searchsorted(self.starts, ticks, side="right") - 1
        fraction = (revised[row] & (interval == death_bin[row])) / steps
        return row, interval, steps, fraction

    def fit(self, ticks, revised):
        _, interval, steps, fraction = self.observations(ticks, revised)
        exposed = np.bincount(interval, weights=steps, minlength=len(self.starts))
        deaths = np.bincount(interval, weights=steps*fraction, minlength=len(self.starts))
        if exposed.sum() == 0:
            raise ValueError("Baseline fitting requires at least one observed risk step")
        shared = (deaths.sum()+.5)/(exposed.sum()+1.)
        hazard = (deaths + 2.*shared)/(exposed + 2.)
        self.log_odds = np.log(hazard) - np.log1p(-hazard)
        return self

    def log_survival(self, correction, ticks):
        """Return log P(K >= k | K >= first interval start) for each input version."""
        age = np.asarray(ticks, dtype=int)
        correction = np.asarray(correction)
        if age.ndim != 1 or correction.shape != (len(age), len(self.starts)) or np.any(age < self.starts[0]):
            raise ValueError("Supply one eligible count and one log-odds correction per interval per version")
        widths = np.diff(self.starts, append=max(age.max(initial=0), self.starts[-1]))
        exposure = np.clip(age[:,None]-self.starts, 0, widths)
        return -(exposure * np.logaddexp(0.,self.log_odds + correction)).sum(axis=1)

    def probability_longer(self, correction, ticks):
        """Chance a new eligible version outlasts a completed version, conditional on unequal counts."""
        below = -np.expm1(self.log_survival(correction, ticks))
        above = np.exp(self.log_survival(correction, np.asarray(ticks)+1))
        return above / (below+above)
