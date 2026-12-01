"""Learn a survival-order correction from the current edit and earlier project patches."""
import torch
from torch import nn


class PatchAttention(nn.Module):
    def __init__(self, inputs, width=96):
        super().__init__()
        self.entry = nn.Sequential(nn.Linear(inputs,width),nn.LayerNorm(width),nn.GELU())
        self.patch = nn.Sequential(nn.Linear(inputs+4,width),nn.LayerNorm(width),nn.GELU())
        self.query = nn.Linear(width,width,bias=False)
        self.key = nn.Linear(width,width,bias=False)
        self.value = nn.Linear(width,width,bias=False)
        self.combine = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.LayerNorm(width))
        self.residual = nn.Linear(width,1)
        self.horizons = nn.Linear(width,8)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, current, previous, relations, visible):
        entry = self.entry(current)
        patch = self.patch(torch.cat((previous,relations),dim=-1))
        logits = (self.key(patch)*self.query(entry)[:,None,:]).sum(-1)/entry.shape[-1]**.5
        weights = logits.masked_fill(~visible,-1e4).softmax(-1) * visible
        summary = (weights[:,:,None]*self.value(patch)).sum(1)
        hidden = self.combine(torch.cat((entry,summary),dim=-1))
        return 4*torch.tanh(self.residual(hidden).squeeze(-1)/4), self.horizons(hidden)
