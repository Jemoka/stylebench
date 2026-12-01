"""Tilt a completed-lifetime distribution by the change in discrete proportional-hazard mass."""
import numpy as np


class CompletedClock:
    def __init__(self, counts, frequency, cumulative, increment):
        self.counts = np.asarray(counts, dtype=int)
        self.frequency = np.asarray(frequency, dtype=float)
        self.cumulative = np.asarray(cumulative, dtype=float)
        self.increment = np.asarray(increment, dtype=float)
        if (not len(self.counts) or np.any(np.diff(self.counts) <= 0) or np.any(self.frequency <= 0)
                or np.any(self.increment <= 0) or np.any(self.cumulative < 0)
                or len({v.shape for v in (self.counts,self.frequency,self.cumulative,self.increment)}) != 1):
            raise ValueError("Expected a sorted empirical duration law and positive hazard increments")
        self.total = self.frequency.sum()

    def probability_longer(self, log_risk, reference, threshold):
        """Condition on observing a revision and then remove probability mass at the earlier count."""
        rate = np.exp(np.clip(np.asarray(log_risk), -8, 8))[:, None]
        base = np.exp(np.clip(reference, -8, 8))
        odds = -(rate - base) * self.cumulative
        odds += np.log(-np.expm1(-rate*self.increment)) - np.log(-np.expm1(-base*self.increment))
        mass = np.exp(odds - odds.max(axis=1,keepdims=True)) * self.frequency
        cdf = np.column_stack((np.zeros(len(rate)),mass.cumsum(axis=1)))
        cdf /= cdf[:, -1:].copy()
        left = cdf[np.arange(len(rate)), np.searchsorted(self.counts, threshold,"left")]
        right = 1-cdf[np.arange(len(rate)), np.searchsorted(self.counts, threshold,"right")]
        return (self.total*right+.5)/(self.total*(right+left)+1.)
