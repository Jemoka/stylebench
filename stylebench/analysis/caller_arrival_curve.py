"""A caller-arrival intensity that changes with the age of a function version."""
import numpy as np
from scipy.optimize import minimize


class CallerArrivalCurve:
    boundaries = np.array([0.,8.,32.,128.,512.,2048.])

    def fit(self, ages, counts, event_ages, features, penalty=80.):
        ages=np.asarray(ages);counts=np.asarray(counts);event_ages=np.asarray(event_ages)
        if (len(ages)!=len(counts) or len(ages)!=len(features) or np.any(ages<=0) or
                np.any(counts<0) or np.any(event_ages<=0) or counts.sum()!=len(event_ages)):
            raise ValueError("Observed caller changes must match the training exposures")
        widths=np.diff(self.boundaries,append=np.inf)
        self.person_commits=np.asarray([np.minimum(np.maximum(ages-left,0),width).sum()
                                       for left,width in zip(self.boundaries,widths)])
        self.events=np.bincount(np.searchsorted(self.boundaries[1:],event_ages,side="left"),minlength=len(widths))
        pooled=(counts.sum()+.5)/(ages.sum()+1.)
        self.rates=(self.events+64.*pooled)/(self.person_commits+64.)
        exposure=self.exposure(ages,np.ones(len(ages)))
        def loss(w):
            raw=features@w[:-1]+w[-1]
            eta=raw.clip(-14,14)
            mean=exposure*np.exp(eta)
            err=(mean-counts)*((raw>=-14)&(raw<=14))
            return (mean.sum()-counts@eta+.5*penalty*(w[:-1]@w[:-1]),
                    np.r_[features.T@err+penalty*w[:-1],err.sum()])
        result=minimize(loss,np.zeros(features.shape[1]+1),jac=True,method="L-BFGS-B",
                        options=dict(maxiter=1600,maxcor=24,ftol=1e-8,gtol=1e-4))
        if not result.success:raise ValueError(result.message)
        self.weights=result.x
        return self

    def multiplier(self, features):
        return np.exp((features@self.weights[:-1]+self.weights[-1]).clip(-8,8))

    def exposure(self, ages, multiplier):
        ages,multiplier=np.broadcast_arrays(ages,multiplier)
        result=np.zeros_like(ages,dtype=float)
        for left,width,rate in zip(self.boundaries,np.diff(self.boundaries,append=np.inf),self.rates):
            result+=np.minimum(np.maximum(ages-left,0),width)*np.minimum(1.,multiplier*rate)
        return result

    def time_at(self, exposure, multiplier):
        """Invert each entry's cumulative intensity, including the final open age interval."""
        exposure,multiplier=np.broadcast_arrays(exposure,multiplier)
        remaining=exposure.copy()
        elapsed=np.zeros_like(remaining,dtype=float)
        for width,rate in zip(np.diff(self.boundaries,append=np.inf),self.rates):
            slope=np.minimum(1.,multiplier*rate)
            used=np.minimum(remaining,width*slope)
            elapsed+=used/slope
            remaining=remaining-used
        return elapsed
