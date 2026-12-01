"""Fit count-specific baseline multipliers shared globally and within predecessor lifetime groups."""
import numpy as np
from scipy.optimize import minimize


class PredecessorCurve:
    starts = np.array([3, 4, 5, 6, 9, 13, 21, 41, 81])

    def __init__(self, cumulative, tail):
        self.cumulative = np.asarray(cumulative, dtype=float)
        self.tail = float(tail)
        if self.cumulative[0] != 0 or np.any(np.diff(self.cumulative) <= 0) or self.tail <= 0:
            raise ValueError("Training baseline must increase from zero and have a positive tail")

    @staticmethod
    def groups(previous):
        previous = np.asarray(previous)
        if np.any((previous != -1) & (previous < 3)):
            raise ValueError("A known count must be at least three")
        return np.searchsorted([3, 4, 6, 9, 13, 25], previous, side="right")

    def exposure(self, ticks):
        offset = np.asarray(ticks, dtype=int) - 3
        if np.any(offset < 0):
            raise ValueError("Count precedes entry")
        end = len(self.cumulative)-1
        return self.cumulative[np.minimum(offset,end)] + self.tail*np.maximum(0,offset-end)

    def observations(self, ticks, events, source_risk, groups):
        rate = np.exp(np.clip(source_risk, -12, 12))
        event = np.asarray(events, dtype=bool)
        bins = np.searchsorted(self.starts, ticks, side="right")-1
        upper = np.r_[self.starts[1:], max(int(np.max(ticks)), self.starts[-1])]
        reached = self.exposure(np.clip(ticks[:, None], self.starts, upper)) - self.exposure(self.starts)
        exposed = np.zeros((7, len(self.starts)))
        np.add.at(exposed, groups, reached * rate[:,None])
        step = rate[event] * (self.exposure(ticks[event]+1) - self.exposure(ticks[event]))
        return exposed, groups[event], bins[event], step

    @staticmethod
    def loss(weights, observed, penalty):
        exposed, groups, bins, step = observed
        global_weights = weights[:exposed.shape[1]]
        deviations = weights[len(global_weights):]
        log_scale = global_weights[None, :] + (deviations.reshape(exposed.shape) if len(deviations) else np.zeros_like(exposed))
        scale = np.exp(log_scale)
        step = step * scale[groups, bins]
        gradient = exposed * scale
        value = gradient.sum() - np.log(-np.expm1(-step)).sum()
        np.add.at(gradient, (groups, bins), -step / np.expm1(np.minimum(step, 700.)))
        value += .5 * (16 * global_weights @ global_weights + penalty * deviations @ deviations)
        global_grad = gradient.sum(axis=0) + 16*global_weights
        grad = np.r_[global_grad, gradient.ravel()+penalty*deviations] if len(deviations) else global_grad
        return value, grad

    def fit(self, observed, penalty=None):
        width = len(self.starts)
        weights = np.zeros(width if penalty is None else width+observed[0].size)
        fit = minimize(self.loss, weights, args=(observed, 0. if penalty is None else penalty),
                       jac=True, method="L-BFGS-B", options={"ftol":1e-12, "gtol":1e-6, "maxiter":700})
        if not fit.success:
            raise ValueError(f"Baseline correction failed: {fit.message}")
        self.scales = np.broadcast_to(fit.x[:width], observed[0].shape).copy()
        if penalty is not None:
            self.scales += fit.x[width:].reshape(self.scales.shape)
        self.scales = np.exp(self.scales)
        return self

    def curves(self):
        # Extend a short fitted grid through the last bin before attaching its analytic tail.
        counts = np.arange(3, max(len(self.cumulative)+3, self.starts[-1]+1))
        step = np.diff(self.exposure(counts))
        bins = np.searchsorted(self.starts, counts[:-1], side="right")-1
        curves = np.column_stack((np.zeros(len(self.scales)), np.cumsum(self.scales[:,bins]*step,axis=1)))
        return curves, self.scales[:,-1] * self.tail
