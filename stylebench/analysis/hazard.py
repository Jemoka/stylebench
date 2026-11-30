"""Discrete hazards with a shared feature effect and an open final tick band."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def exposure(ticks, bands):
    """Count successful ticks in each band. A censor at t only establishes T >= t."""
    limits = np.diff(bands, append=np.inf)
    return np.clip(np.asarray(ticks)[:, None] - bands, 0, limits)


class Hazard:
    def __init__(self, bands, penalty):
        self.bands = np.asarray(bands)
        self.penalty = penalty

    def counts(self, ticks, ended):
        survived = exposure(ticks, self.bands)
        deaths = (np.searchsorted(self.bands[1:], ticks, side="right")[:, None]
                  == np.arange(len(self.bands))) * np.asarray(ended)[:, None]
        return survived, deaths

    def logits(self, features):
        return self.intercepts + (features @ self.weights)[:, None]

    def fit(self, features, ticks, ended):
        survived, deaths = self.counts(ticks, ended)
        n_bands = len(self.bands)

        def objective(params):
            intercepts, weights = params[:n_bands], params[n_bands:]
            logits = intercepts + (features @ weights)[:, None]
            errors = (survived + deaths) * expit(logits) - deaths
            # Half an endpoint and half a surviving tick keep empty-band hazards finite.
            loss = (survived * np.logaddexp(0, logits) + deaths * np.logaddexp(0, -logits)).sum()
            loss += 0.5 * (np.logaddexp(0, intercepts) + np.logaddexp(0, -intercepts)).sum()
            loss += 0.5 * ((self.penalty * weights) @ weights)
            grad = np.r_[errors.sum(axis=0) + expit(intercepts) - 0.5,
                         features.T @ errors.sum(axis=1) + self.penalty * weights]
            return loss, grad

        result = minimize(objective, np.zeros(n_bands + features.shape[1]), method="L-BFGS-B",
                          jac=True, options={"maxiter": 2000, "ftol": 1e-12})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"Hazard fit failed: {result.message}")
        self.intercepts, self.weights = result.x[:n_bands], result.x[n_bands:]
        return self

    def score(self, features, ticks, ended):
        survived, deaths = self.counts(ticks, ended)
        logits = self.logits(features)
        return -(survived * np.logaddexp(0, logits) + deaths * np.logaddexp(0, -logits)).sum(axis=1)

    def survival(self, features, horizons):
        return np.exp(-np.logaddexp(0, self.logits(features)) @ exposure(horizons, self.bands).T)
