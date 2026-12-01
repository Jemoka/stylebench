"""Neural proportional hazards with tied events on the integer caller-change clock."""

import torch
from torch import nn


class BreslowRiskSets:
    """Keep the same exposure and censoring convention as CoxHazard."""

    def __init__(self, ticks, ended):
        self.event = torch.as_tensor(ended, dtype=torch.bool)
        self.stop = torch.as_tensor(ticks, dtype=torch.long) + self.event.long()
        if len(self.stop) == 0 or not self.event.any() or (self.stop < self.event.long()).any():
            raise ValueError("Expected nonnegative post-entry ticks and at least one event")
        size = int(self.stop.max()) + 1
        self.deaths = self.stop[self.event].bincount(minlength=size).double()
        self.risk = self.stop.bincount(minlength=size).flip([0]).cumsum(0).flip([0])
        self.observed = self.deaths > 0
        self.baseline = self.deaths / self.risk
        self.exposure = self.baseline.cumsum(0)[self.stop]

    def loss(self, log_risk, *, fixed):
        """Mean negative log likelihood per event, centered at zero log risk."""
        if fixed:
            expected = self.exposure @ torch.expm1(log_risk)
        else:
            totals = torch.zeros_like(self.deaths).index_add(0, self.stop, log_risk.exp())
            risk = totals.flip([0]).cumsum(0).flip([0])
            log_ratio = (risk[self.observed] / self.risk[self.observed]).log()
            expected = self.deaths[self.observed] @ log_ratio
        return (expected - log_risk[self.event].sum()) / self.deaths.sum()


class NeuralCox(nn.Sequential):
    """Predict a single log hazard ratio from a version's entry-time features."""

    def __init__(self, inputs, width):
        super().__init__(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width // 2),
                         nn.Tanh(), nn.Linear(width // 2, 1, bias=False), nn.Flatten(start_dim=0))
