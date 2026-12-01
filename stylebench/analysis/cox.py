"""Shared proportional hazards on the caller-change clock, with Breslow ties."""

import numpy as np
from scipy.optimize import minimize


class CoxHazard:
    """Estimate Metadata effects with a profiled or a frozen no-input baseline."""

    def __init__(self, penalty, *, freeze_baseline):
        self.penalty = penalty
        self.freeze_baseline = freeze_baseline

    def fit(self, features, ticks, ended):
        """Fit on successes after entry. A change follows the last successful tick."""
        features = np.asarray(features, dtype=float)
        ended = np.asarray(ended, dtype=bool)
        ticks = np.asarray(ticks)
        if (ticks.shape != ended.shape or len(ticks) != len(features) or features.ndim != 2
                or ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer) or np.any(ticks < 0)
                or not ended.any() or self.penalty <= 0):
            raise ValueError("Need aligned features, nonnegative integer ticks, events and positive ridge")
        stop = ticks + ended
        deaths = np.bincount(stop[ended], minlength=stop.max() + 1)
        at_risk = np.bincount(stop)[::-1].cumsum()[::-1]
        base = deaths / at_risk
        observed = deaths > 0

        def objective(weights):
            eta = features @ weights
            relative = np.exp(eta)
            risk = np.bincount(stop, weights=relative)[::-1].cumsum()[::-1]
            if self.freeze_baseline:
                increments = base
                loss = base @ risk
            else:
                increments = deaths / risk
                loss = deaths[observed] @ np.log(risk[observed])
            loss += .5 * self.penalty * (weights @ weights) - eta[ended].sum()
            errors = relative * increments.cumsum()[stop] - ended
            gradient = features.T @ errors + self.penalty * weights
            return loss, gradient

        opt = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                       options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
        if not opt.success or not np.isfinite(opt.fun):
            raise RuntimeError(f"Cox fit failed: {opt.message}")
        self.weights = opt.x
        weighted = np.bincount(stop, weights=np.exp(features @ self.weights))[::-1].cumsum()[::-1]
        self.increments = base if self.freeze_baseline else deaths / weighted
        return self
