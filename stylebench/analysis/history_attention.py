"""Learn a proportional-hazard correction from a function's previously revised versions."""
import torch
from torch import nn


class HistoryAttention(nn.Module):
    def __init__(self, embedding_width=0, width=48):
        super().__init__()
        self.width = width
        self.project = nn.Linear(embedding_width, width) if embedding_width else None
        self.observations = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.default = nn.Parameter(torch.zeros(width))
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.risk = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width),
                                  nn.GELU(), nn.Dropout(.15), nn.Linear(width, 1))
        nn.init.zeros_(self.risk[-1].weight)
        nn.init.zeros_(self.risk[-1].bias)

    def forward(self, observations, present, current=None, predecessors=None):
        """Read log count, elapsed commits and recency rank for each already completed version."""
        batch = len(observations)
        old = self.observations(observations)
        new = self.default.expand(batch, -1)
        if self.project is not None:
            new = self.project(current)
            old = old + self.project(predecessors)
        # A learned shared value covers functions with no previous complete observation.
        memory = torch.cat((self.default.expand(batch, 1, -1), old), dim=1)
        available = torch.cat((present.new_ones(batch, 1), present), dim=1)
        similarity = (self.key(memory) * self.query(new)[:, None]).sum(-1) / self.width**.5
        weights = similarity.masked_fill(~available, -torch.inf).softmax(dim=1)
        summary = (weights[..., None] * self.value(memory)).sum(1)
        return self.risk(torch.cat((new, summary), dim=1)).squeeze(-1)
