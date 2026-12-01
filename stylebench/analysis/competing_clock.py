"""Predict caller-change counts by combining the time to revision with the rate of caller edits."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaincinv, logsumexp
from sklearn.preprocessing import StandardScaler


class CompetingClock:
    """Cox revision times in repository commits and Poisson caller arrivals on that same clock."""

    def __init__(self,penalty=80.,quadrature=12):
        self.penalty=penalty
        self.quantiles=(np.arange(quadrature)+.5)/quadrature

    def fit(self,features,commits,caller_changes,revised):
        commits=np.asarray(commits,dtype=int)
        ticks=np.asarray(caller_changes,dtype=int)
        revised=np.asarray(revised,dtype=bool)
        if (len(features)!=len(commits) or ticks.shape!=commits.shape or revised.shape!=ticks.shape or
                np.any(commits<=0) or np.any(ticks<0) or np.any(ticks>commits) or not revised.any()):
            raise ValueError("Expected aligned positive observation times and valid caller-change counts")
        self.scaler=StandardScaler().fit(features)
        x=self.scaler.transform(features).clip(-6,6)
        at_risk=np.bincount(commits)[::-1].cumsum()[::-1]
        deaths=np.bincount(commits[revised],minlength=len(at_risk))
        self.cumulative=np.cumsum(deaths/np.maximum(at_risk,1))
        end=int(np.quantile(commits,.9))
        self.tail=(deaths[end:].sum()+.5)/(at_risk[end:].sum()+1)
        self.base_rate=(ticks.sum()+.5)/(commits.sum()+1.)
        self.weights=[]
        for y,exposure in [(revised,self.cumulative[commits]),(ticks,commits*self.base_rate)]:
            # Both likelihoods have a known exposure offset, one event count, and a ridge correction.
            def objective(w):
                raw=x@w[:-1]+w[-1]
                eta=raw.clip(-14,14)
                expected=exposure*np.exp(eta)
                value=expected.sum()-y@eta+.5*self.penalty*(w[:-1]@w[:-1])
                residual=(expected-y)*((raw>=-14)&(raw<=14))
                gradient=np.r_[x.T@residual+self.penalty*w[:-1],residual.sum()]
                return value,gradient
            result=minimize(objective,np.zeros(x.shape[1]+1),method="L-BFGS-B",jac=True,
                            options=dict(maxiter=1600,maxcor=24,ftol=1e-8,gtol=1e-4))
            if not result.success:
                raise ValueError(result.message)
            self.weights.append(result.x)
        return self

    def rates(self,features):
        x=self.scaler.transform(features).clip(-6,6)
        own,caller=[np.exp((x@w[:-1]+w[-1]).clip(-8,8)) for w in self.weights]
        return own,np.minimum(1.,self.base_rate*caller)

    def log_survival(self,own,caller,k):
        """Integrate revision survival at the random time of the k-th caller-changing commit."""
        k=np.asarray(k,dtype=int)
        if np.any(k<1) or np.any(caller<=0):
            raise ValueError("The requested arrival number and caller rates must be positive")
        unique,inverse=np.unique(k,return_inverse=True)
        steps=gammaincinv(unique[:,None],self.quantiles)[inverse]/caller[:,None]
        last=len(self.cumulative)-1
        exposure=np.interp(steps,np.arange(last+1),self.cumulative)+np.maximum(0.,steps-last)*self.tail
        return logsumexp(-own[:,None]*exposure,axis=1)-np.log(len(self.quantiles))

    def probability_longer(self,own,caller,previous,origin=3):
        previous=np.asarray(previous,dtype=int)
        if np.any(previous<origin):
            raise ValueError("The earlier observed version must reach the matching origin")
        entered=self.log_survival(own,caller,np.full_like(previous,origin))
        reached=self.log_survival(own,caller,previous)
        passed=self.log_survival(own,caller,previous+1)
        below=-np.expm1(np.minimum(0.,reached-entered))
        above=np.exp(np.minimum(0.,passed-entered))
        probability=np.divide(above,above+below,out=np.zeros_like(above),where=(above+below)>0)
        return np.where(previous==origin,1.,probability)
