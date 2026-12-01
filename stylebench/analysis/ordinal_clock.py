"""Learn changes in duration within a function and update its baseline from observed versions."""
import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class OrdinalClock:
    """A Gaussian random intercept on ranks of discrete completed lifetimes, conditional on eligibility."""

    def __init__(self, penalty=120.):
        self.penalty = penalty

    def bounds(self, ticks):
        ticks = np.asarray(ticks)
        n = len(self.law)
        left = (np.searchsorted(self.law, ticks, side="left") + .25) / (n + .5)
        right = (np.searchsorted(self.law, ticks, side="right") + .25) / (n + .5)
        lower = np.where(ticks == self.origin, -np.inf, ndtri(left))
        return lower, ndtri(right)

    def moments(self, ticks):
        """First two conditional moments of a standard-normal rank in each observed count's interval."""
        lower, upper = self.bounds(ticks)
        pdf_left = np.exp(-.5 * lower**2) / np.sqrt(2*np.pi)
        pdf_right = np.exp(-.5 * upper**2) / np.sqrt(2*np.pi)
        mass = ndtr(upper) - ndtr(lower)
        known = mass > 1e-12
        denominator = np.where(known, mass, 1.)
        mean = np.where(known, (pdf_left-pdf_right)/denominator, upper)
        moment = 1 + (np.where(np.isfinite(lower),lower,0.)*pdf_left-upper*pdf_right)/denominator
        variance = np.where(known, np.clip(moment-mean**2, 0., 1.), 0.)
        return mean, variance

    def fit(self, features, ticks, sites, *, origin=3):
        ticks = np.asarray(ticks, dtype=int)
        if len(ticks) != len(features) or len(ticks) != len(sites) or np.any(ticks < origin):
            raise ValueError("Expected eligible completed counts with aligned features and function identities")
        self.origin = origin
        self.law = np.sort(ticks)
        rank, uncertainty = self.moments(ticks)
        self.scaler = StandardScaler().fit(features)
        x = self.scaler.transform(features).clip(-6,6)
        _, group = np.unique(sites, return_inverse=True)
        n = np.bincount(group)
        centers = np.zeros((len(n),x.shape[1]))
        np.add.at(centers,group,x)
        centers /= n[:,None]
        y_center = np.bincount(group,weights=rank)/n
        w = 1/np.sqrt(n[group])
        w /= w.mean()
        self.population = Ridge(alpha=self.penalty*3).fit(x,rank,sample_weight=w)
        dx, dy = x-centers[group], rank-y_center[group]
        self.within = Ridge(alpha=self.penalty,fit_intercept=False).fit(dx,dy,sample_weight=w)
        residual = dy-self.within.predict(dx)
        freedom = len(rank)-len(n)
        if freedom == 0:
            raise ValueError("At least one function must have multiple observed versions")
        self.noise = np.clip(residual@residual/freedom + uncertainty.mean(), .12, 1.5)
        total = np.average((rank-self.population.predict(x))**2 + uncertainty,weights=w)
        self.between = max(.025,total-self.noise)
        return self

    def effects(self, features):
        x = self.scaler.transform(features).clip(-6,6)
        return self.population.predict(x), self.within.predict(x)

    def probability_longer(self, population, contrast, previous, *, membership=None, history_scale=1.):
        """Forecast from population means and group each observed count with its own new version."""
        previous = np.asarray(previous, dtype=int)
        population = np.atleast_1d(population)
        groups = np.zeros(len(previous),dtype=int) if membership is None else np.asarray(membership,dtype=int)
        if (len(previous) != len(contrast) or groups.shape != previous.shape or history_scale <= 0 or
                np.any(groups < 0) or np.any(groups >= len(population))):
            raise ValueError("Each completed predecessor needs one current-minus-previous contrast")
        z, ambiguity = self.moments(previous)
        precision = history_scale/(self.noise+ambiguity)
        variance = 1/(1/self.between+np.bincount(groups,weights=precision,minlength=len(population)))
        evidence = np.bincount(groups,weights=precision*(z+contrast),minlength=len(population))
        mean = (variance*(population/self.between+evidence))[groups]
        sd = np.sqrt(self.noise+variance[groups])
        lo, hi = self.bounds(previous)
        above, below = ndtr((mean-hi)/sd), ndtr((lo-mean)/sd)
        return above/np.maximum(above+below,np.finfo(float).tiny)
