"""Adjust order odds for the time remaining to observe a function revision."""
import numpy as np


class DeadlineAdjustment:
    def __init__(self, counts, elapsed_days, strength=64.):
        self.counts=np.asarray(counts)
        self.days=np.asarray(elapsed_days,dtype=float)
        self.strength=strength
        if (self.counts.ndim!=1 or self.counts.shape!=self.days.shape or not len(self.days)
                or not np.isfinite(self.days).all() or np.any(self.days<0) or strength<0):
            raise ValueError("Expected aligned observed durations and a nonnegative shrinkage strength")

    def __call__(self, thresholds, remaining_days):
        """Return the calendar-window correction to the unconditional strict-order log odds."""
        k,h=np.broadcast_arrays(thresholds,remaining_days)
        if np.any(h<0) or not np.isfinite(h).all():
            raise ValueError("Remaining observation time must be finite and nonnegative")
        adjusted=np.zeros(k.shape,dtype=float)
        limited=h<self.days.max()
        for value in np.unique(k[limited]):
            ids=(k==value)&limited
            above=np.sort(self.days[self.counts>value])
            below=np.sort(self.days[self.counts<value])
            p=(len(above)+.5)/(len(above)+len(below)+1)
            a=np.searchsorted(above,h[ids],side="right")+.5+self.strength*p
            b=np.searchsorted(below,h[ids],side="right")+.5+self.strength*(1-p)
            adjusted[ids]=np.log(a/b)-np.log(p/(1-p))
        return adjusted
