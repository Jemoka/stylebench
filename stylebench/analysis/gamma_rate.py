"""Gamma-distributed activity rates shared by earlier versions of a function."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaincinv, gammaln


class GammaRate:
    def __init__(self, shape, rate):
        self.shape=np.asarray(shape,dtype=float)
        self.rate=np.asarray(rate,dtype=float)
        if np.any(self.shape<=0) or np.any(self.rate<=0):
            raise ValueError("Gamma shape and rate must be positive")

    @classmethod
    def fit(cls, groups, counts, exposure):
        """Estimate a mean-one population prior from each group's events and predicted exposure."""
        counts=np.asarray(counts);exposure=np.asarray(exposure)
        if len(counts)!=len(exposure) or len(groups)!=len(counts) or np.any(counts<0) or np.any(exposure<0):
            raise ValueError("Each event count needs a group and a nonnegative model exposure")
        _,idx=np.unique(groups,return_inverse=True)
        y=np.bincount(idx,weights=counts);h=np.bincount(idx,weights=exposure)
        def loss(log_shape):
            a=np.exp(log_shape)
            return -np.sum(gammaln(a+y)-gammaln(a)+a*np.log(a)-(a+y)*np.log(a+h))
        fit=minimize_scalar(loss,bounds=(np.log(.25),np.log(256.)),method="bounded")
        if not fit.success:raise ValueError(fit.message)
        shape=np.exp(fit.x)
        return cls(shape,shape)

    def update(self, counts, exposure):
        return GammaRate(self.shape+counts,self.rate+exposure)

    def log_survival(self, cumulative_hazard):
        return -self.shape*np.log1p(cumulative_hazard/self.rate)

    def arrival_exposure(self, count, quantile):
        """Invert the Gamma-mixed waiting distribution for the count-th Poisson arrival."""
        fraction=betaincinv(count,self.shape,quantile)
        return self.rate*fraction/(1-fraction)
