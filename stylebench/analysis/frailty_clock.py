"""Predict a caller-clock duration conditional on completed versions in the same function."""
import numpy as np
from scipy.special import logsumexp, roots_genlaguerre


class FrailtyClock:
    """A discrete survival curve with multiplicative gamma frailty shared across versions."""

    def __init__(self, ticks, revised, *, origin=3, shape=4., smoothing=2., nodes=32):
        ticks = np.asarray(ticks, dtype=int)
        revised = np.asarray(revised, dtype=bool)
        if ticks.ndim != 1 or not len(ticks) or ticks.shape != revised.shape or np.any(ticks < origin):
            raise ValueError("Expected aligned durations and revision indicators at or above the origin")
        if shape <= 0 or smoothing <= 0 or nodes < 2:
            raise ValueError("Expected positive distribution parameters and at least two quadrature nodes")
        self.origin = origin
        self.shape = shape
        age = ticks - origin
        failed = np.bincount(age[revised], minlength=age.max() + 1)
        # A censored duration c establishes survival through the opportunity before c.
        stop = age + revised.astype(int)
        at_risk = np.bincount(stop, minlength=len(failed) + 1)[::-1].cumsum()[::-1][1:]
        shared = (failed.sum() + .5) / (at_risk.sum() + 1)
        hazard = (failed + smoothing * shared) / (at_risk + smoothing)
        self.log_survival = np.r_[0., np.cumsum(np.log1p(-hazard))]
        self.tail_log_survival = np.log1p(-shared)
        x, weights = roots_genlaguerre(nodes, shape - 1)
        self.rates = x / shape
        self.log_prior = np.log(weights / weights.sum())

    def cumulative(self, ticks):
        """Return the baseline cumulative hazard through the opportunity at each count."""
        offset = np.maximum(0, np.asarray(ticks, dtype=int) - self.origin + 1)
        last = len(self.log_survival) - 1
        log_marginal = self.log_survival[np.minimum(offset, last)] + np.maximum(0, offset - last) * self.tail_log_survival
        # The marginal survival under a Gamma(shape, rate=shape) frailty is (1 + H/shape)^(-shape).
        return self.shape * np.expm1(np.minimum(-log_marginal / self.shape, 300.))

    def evidence(self, ticks, revised=True, log_risk=0.):
        """Log likelihood of each frailty node from one previously observed version."""
        rate = self.rates * np.exp(log_risk)
        before = self.cumulative(ticks - 1)
        if not revised:
            return -rate * before
        increment = self.cumulative(ticks) - before
        return -rate * before + np.log(-np.expm1(-rate * increment))

    def probability_longer(self, ticks, *, evidence=None, log_risk=0.):
        """Probability of a longer new duration, conditional on unequal durations."""
        log_weight = self.log_prior if evidence is None else self.log_prior + np.asarray(evidence)
        mass = np.exp(log_weight - logsumexp(log_weight))
        rate = self.rates * np.exp(log_risk)
        longer = np.exp(-np.multiply.outer(self.cumulative(ticks), rate)) @ mass
        shorter = -np.expm1(-np.multiply.outer(self.cumulative(np.asarray(ticks) - 1), rate)) @ mass
        return longer / np.maximum(np.finfo(float).tiny, longer + shorter)
