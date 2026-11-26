"""Estimate P(T >= k) on the integer exposure clock from endpoints and lower bounds."""

import numpy as np


def empirical_curve(ticks, ended):
    """Return the supported integer horizons, survival and observed risk counts.

    A censor at k establishes k successful ticks and exits before the trial
    for tick k+1. A death at k participates in that trial and fails it.
    """
    ticks = np.asarray(ticks, dtype=int)
    ended = np.asarray(ended, dtype=bool)
    if len(ticks) == 0:
        return np.array([], dtype=int), np.array([]), np.array([], dtype=int)
    deaths = np.bincount(ticks[ended], minlength=ticks.max() + 1)
    observed = np.bincount(ticks, minlength=len(deaths))
    risk = len(ticks) - observed.cumsum() + deaths
    use = risk > 0
    surv = np.r_[1., np.cumprod(1 - deaths[use] / risk[use])]
    return np.arange(len(surv)), surv, np.r_[risk[use], 0]
