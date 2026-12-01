"""A discrete caller-change clock with contextual corrections to a shared Weibull mixture."""
import math

import torch
from torch import nn


class WeibullClock(nn.Module):
    def __init__(self, inputs, width=32, components=4):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(components))
        self.log_scale = nn.Parameter(torch.linspace(math.log(.5), math.log(30.), components))
        self.log_shape = nn.Parameter(torch.zeros(components))
        self.context = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.LayerNorm(width),
                                     nn.Linear(width, 2 * components))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def log_survival(self, features, counts):
        """Log P(K >= k), including the point k=0."""
        weight, scale = self.context(features).chunk(2, dim=-1)
        log_mix = (self.weights + weight).log_softmax(dim=-1)
        log_time = counts.clamp(min=1).log().unsqueeze(-1)
        log_scale = (self.log_scale + scale).clamp(-6, 12)
        shape = self.log_shape.clamp(-2, 2).exp()
        cumulative = ((log_time - log_scale) * shape).clamp(max=16).exp()
        cumulative = torch.where(counts.unsqueeze(-1) > 0, cumulative, 0.)
        return torch.logsumexp(log_mix - cumulative, dim=-1)

    def log_likelihood(self, features, ticks, revised):
        """Log mass for revisions and log surviving mass for right censoring."""
        reached = self.log_survival(features, ticks)
        passed = self.log_survival(features, ticks + 1)
        log_mass = reached + torch.log(-torch.expm1((passed - reached).clamp(max=-1e-7)))
        return torch.where(revised, log_mass, reached)

    def probability_longer(self, features, previous, origin=3):
        """P(K > previous | K >= origin, K != previous)."""
        entered = self.log_survival(features, torch.full_like(previous, origin))
        reached = self.log_survival(features, previous)
        passed = self.log_survival(features, previous + 1)
        below = -torch.expm1((reached - entered).clamp(max=0.))
        above = (passed - entered).exp()
        return above / (above + below).clamp(min=torch.finfo(above.dtype).tiny)
