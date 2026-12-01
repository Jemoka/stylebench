"""Learn a score at entry while keeping every previously issued score fixed."""
import torch
from torch import nn


class SequentialOrder(nn.Module):
    """Learn corrections to pair probabilities against earlier completed versions.

    Features have shape (batch, versions, inputs). The accompanying log odds
    summarize the historical chance of beating each *observed* duration. The
    step for a new version reads log odds only for earlier completed versions.
    """

    def __init__(self, inputs, width=24, window=32, temperature=.3):
        super().__init__()
        self.window = window
        self.temperature = temperature
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.LayerNorm(width))
        self.center = nn.Linear(width, 1)
        self.adjust = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1))
        for layer in (self.center, self.adjust[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features, observed_log_odds):
        embedding = self.encoder(features)
        centers = self.center(embedding).squeeze(-1)
        issued = [centers[:, 0]]
        for t in range(1, features.shape[1]):
            start = max(0, t - self.window)
            previous = torch.stack(issued[start:], dim=1)
            offsets = observed_log_odds[:, start:t]
            current = embedding[:, t:t+1].expand_as(embedding[:, start:t])
            lag = torch.arange(t-start, 0, -1, device=current.device, dtype=current.dtype) / self.window
            pair = torch.cat((current, current - embedding[:, start:t], offsets.unsqueeze(-1),
                              lag.expand_as(offsets).unsqueeze(-1)), dim=-1)
            probability = (offsets + self.adjust(pair).squeeze(-1)).sigmoid()
            scores, order = previous.sort(dim=1, stable=True)
            gains = (2 * probability.gather(1, order) - 1).cumsum(dim=1)
            gains = torch.cat((torch.zeros_like(gains[:, :1]), gains), dim=1)
            position = torch.cat((scores[:, :1] - 1, (scores[:, :-1] + scores[:, 1:]) / 2,
                                  scores[:, -1:] + 1), dim=1)
            reward = gains - .01 * (position - centers[:, t:t+1]).square()
            boundary = torch.ones_like(reward, dtype=torch.bool)
            boundary[:, 1:-1] = scores[:, :-1] < scores[:, 1:]
            reward = reward.masked_fill(~boundary, -torch.inf)
            selected = position.gather(1, reward.argmax(dim=1, keepdim=True)).squeeze(1)
            if self.training:
                smooth = ((reward / self.temperature).softmax(dim=1) * position).sum(dim=1)
                selected = selected.detach() + (smooth - smooth.detach())
            issued.append(selected)
        return torch.stack(issued, dim=1)
