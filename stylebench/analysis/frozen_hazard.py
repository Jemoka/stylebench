"""Discrete proportional hazards with one frozen shared curve and one learned log risk per version."""
import numpy as np
import torch
from torch import nn


class FrozenHazard(nn.Module):
    def __init__(self, ticks, revised, origin=3):
        super().__init__()
        self.origin=origin
        ticks=np.asarray(ticks,dtype=int)-origin
        revised=np.asarray(revised,dtype=bool)
        if not len(ticks) or ticks.shape!=revised.shape or np.any(ticks<0) or not revised.any():
            raise ValueError("A shared hazard requires valid exposures with at least one observed revision")
        stop=ticks+revised
        width=int(ticks.max())+1
        deaths=np.bincount(ticks[revised],minlength=width)
        risk=np.bincount(stop,minlength=width+1)[::-1].cumsum()[::-1][1:]
        tail=(deaths.sum()+.5)/(risk.sum()+1.)
        # Two pooled risk steps keep unobserved counts and the final observed change finite.
        step=-np.log1p(-(deaths+2*tail)/(risk+2))
        self.register_buffer("cumulative",torch.tensor(np.r_[0.,step.cumsum()],dtype=torch.float32))
        self.register_buffer("tail",torch.tensor(-np.log1p(-tail),dtype=torch.float32))

    @classmethod
    def from_baseline(cls,cumulative,tail,origin=3):
        """Restore the fitted curve without requiring the original training outcomes."""
        curve=torch.as_tensor(cumulative,dtype=torch.float32)
        rate=torch.as_tensor(tail,dtype=torch.float32)
        if (curve.ndim!=1 or len(curve)<2 or curve[0]!=0 or not torch.isfinite(curve).all()
                or torch.any(curve[1:]<curve[:-1]) or rate.ndim!=0 or not torch.isfinite(rate) or rate<=0):
            raise ValueError("Invalid frozen cumulative hazard")
        result=cls.__new__(cls)
        nn.Module.__init__(result)
        result.origin=origin
        result.register_buffer("cumulative",curve)
        result.register_buffer("tail",rate)
        return result

    def exposure(self,ticks):
        age=ticks.long()-self.origin
        if torch.any(age<0):
            raise ValueError("Caller-change count precedes the fitted origin")
        last=len(self.cumulative)-1
        return self.cumulative[age.clamp(max=last)]+(age-last).clamp(min=0)*self.tail

    def log_likelihood(self,risk,ticks,revised):
        reached=self.exposure(ticks)
        delta=self.exposure(ticks+1)-reached
        rate=risk.clamp(-8,8).exp()
        mass=torch.log(-torch.expm1(-delta*rate))
        return -reached*rate+torch.where(revised,mass,0.)

    def probability_longer(self,risk,previous):
        rate=risk.clamp(-8,8).exp()
        below=-torch.expm1(-self.exposure(previous)*rate)
        above=(-self.exposure(previous+1)*rate).exp()
        return above/(above+below).clamp_min(torch.finfo(above.dtype).tiny)
