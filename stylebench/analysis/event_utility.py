"""Predict survival utilities from the history of caller edits and target edits."""
import torch
from torch import nn


class EventUtility(nn.Module):
    def __init__(self, continuous: int, hidden: int):
        super().__init__()
        self.symbols = nn.Embedding(37, 16, padding_idx=0)
        self.history = nn.GRU(16, hidden, batch_first=True)
        self.context = nn.Sequential(nn.Linear(continuous,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Dropout(.12),
                                     nn.Linear(hidden,3))

    def forward(self, events, context):
        _, final = self.history(self.symbols(events))
        return self.readout(torch.cat((final[-1],self.context(context)),dim=1))
