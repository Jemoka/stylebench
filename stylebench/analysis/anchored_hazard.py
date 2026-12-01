"""Estimate code-conditioned proportional hazards and summarize completed predecessor exposures."""
import numpy as np
from scipy.optimize import minimize


class ProportionalRisk:
    """One log relative hazard per version, fit against a previously estimated baseline."""

    def __init__(self, penalty):
        self.penalty = float(penalty)

    @staticmethod
    def loss(coefficients, design, offset, exposure, increment, event, penalty):
        raw = design @ coefficients + offset
        risk = np.exp(raw.clip(-12, 12))
        step = risk * increment
        loss = risk * exposure - event * np.log(-np.expm1(-step))
        slope = risk * exposure - event * step / np.expm1(np.minimum(step, 700.))
        slope *= (raw > -12) & (raw < 12)
        ridge = penalty * coefficients.copy()
        ridge[0] = 0.
        return loss.mean() + .5 * ridge @ coefficients, design.T @ (slope / len(slope)) + ridge

    def fit(self, features, offset, exposure, increment, event):
        if not len(features) or np.any(increment <= 0) or np.any(exposure < 0):
            raise ValueError("Each observation needs nonnegative exposure and a positive hazard step")
        self.center = np.mean(features, axis=0, dtype=np.float64)
        self.scale = np.std(features, axis=0, dtype=np.float64)
        self.scale[self.scale < 1e-8] = 1.
        design = np.column_stack((np.ones(len(features)), ((features - self.center) / self.scale).clip(-6, 6)))
        fit = minimize(self.loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                       args=(design, offset, exposure, increment, event, self.penalty),
                       options={"maxiter": 400, "ftol": 1e-10, "gtol": 1e-6})
        if not fit.success:
            raise ValueError(f"Proportional hazard optimization failed: {fit.message}")
        self.coefficients = fit.x
        self.iterations = int(fit.nit)
        return self

    def __call__(self, features):
        normalized = ((features - self.center) / self.scale).clip(-6, 6)
        return self.coefficients[0] + normalized @ self.coefficients[1:]


def predecessor_exposures(offsets, older, counts, source_risk, cumulative_midpoint):
    """Summarize the last 1, 4, 16 and 32 completed versions available at each new birth."""
    lengths = np.diff(offsets)
    now = np.repeat(np.arange(len(lengths)), lengths)
    if len(now) != len(older) or len(counts) != len(now) or np.any(older >= now):
        raise ValueError("Every predecessor must precede its forecast")
    if np.any(counts < 3) or np.any(cumulative_midpoint <= 0) or len(source_risk) != len(lengths):
        raise ValueError("Each known count needs a positive baseline exposure")
    distance = offsets[now + 1] - np.arange(len(now))
    old_risk = source_risk[older].clip(-12, 12)
    observed = np.log(cumulative_midpoint) + old_risk
    result = []
    for window in (1, 4, 16, 32):
        use = distance <= window
        indices = now[use]
        n = np.minimum(lengths, window)
        denominator = np.maximum(n, 1)
        result.append(np.log1p(n))
        for value in (np.log(counts), old_risk, observed, observed ** 2):
            result.append(np.bincount(indices, weights=value[use], minlength=len(n)) / denominator)
    return np.column_stack(result)
