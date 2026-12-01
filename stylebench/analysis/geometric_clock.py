"""A shared mixture of discrete caller-clock lifetimes with learned contextual weights."""
import numpy as np
import torch
from torch import nn


class GeometricBaseline:
    def __init__(self, components: int):
        if components < 1:
            raise ValueError("Expected at least one geometric component")
        self.components=components

    def fit(self,ticks,ended):
        ticks=np.asarray(ticks,dtype=float);ended=np.asarray(ended,dtype=float)
        if ticks.shape!=ended.shape or np.any(ticks<0) or not ended.any():
            raise ValueError("Expected observed successes, censored lower bounds, and at least one revision")
        probability=np.linspace(.15,.985,self.components)
        prior=np.full(self.components,1/self.components)
        for _ in range(1000):
            logits=np.log(prior)+ticks[:,None]*np.log(probability)+ended[:,None]*np.log1p(-probability)
            weights=np.exp(logits-np.logaddexp.reduce(logits,axis=1,keepdims=True))
            next_prior=(weights.sum(0)+.5)/(len(ticks)+.5*self.components)
            successes=weights.T@ticks
            next_probability=(successes+.5)/(successes+weights.T@ended+1)
            done=np.max(np.abs(next_probability-probability))<1e-8 and np.max(np.abs(next_prior-prior))<1e-8
            prior,probability=next_prior,next_probability
            if done:break
        order=np.argsort(probability)
        self.probability=probability[order];self.prior=prior[order]
        return self


class GeometricUtility(nn.Module):
    def __init__(self,input_size,hidden,baseline,*,scalar):
        super().__init__()
        self.scalar=scalar
        count=1 if scalar else len(baseline.prior)
        self.context=nn.Sequential(nn.Linear(input_size,hidden),nn.LayerNorm(hidden),nn.SiLU(),
                                   nn.Dropout(.15),nn.Linear(hidden,count))
        nn.init.zeros_(self.context[-1].weight); nn.init.zeros_(self.context[-1].bias)
        p=torch.tensor(baseline.probability,dtype=torch.float32)
        self.register_buffer("log_p",p.log())
        self.register_buffer("log_q",torch.log1p(-p))
        self.register_buffer("log_prior",torch.tensor(baseline.prior,dtype=torch.float32).log())
        scale=torch.logit(p)
        self.register_buffer("order",(scale-scale.mean())/scale.std(unbiased=False).clamp_min(.01))

    def forward(self,x):
        adjustment=self.context(x)
        if self.scalar:adjustment=adjustment*self.order
        return torch.log_softmax(self.log_prior+adjustment,dim=1)

    def log_likelihood(self,log_weights,ticks,ended):
        return torch.logsumexp(log_weights+ticks[:,None]*self.log_p+ended[:,None]*self.log_q,dim=1)

    def utility(self,log_weights,condition=0):
        # Condition on a registered number of successes and compare to one shared reference version.
        weights=torch.softmax(log_weights+condition*self.log_p,dim=1)
        reference=torch.softmax(self.log_prior+condition*self.log_p,dim=0)
        p=self.log_p.exp()
        # Row i holds the probability that component i outlasts each reference component.
        win=p[:,None]*(1-p[None,:])/(1-p[:,None]*p[None,:])
        return ((weights@(win@reference)).clamp_min(1e-9).log()-
                (weights@(win.T@reference)).clamp_min(1e-9).log())
