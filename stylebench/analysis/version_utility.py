"""Combine a function's previous completed versions with its current code embedding."""
import torch
from torch import nn


class VersionUtility(nn.Module):
    def __init__(self, previous_features: int, current_features: int, hidden: int):
        super().__init__()
        self.previous = nn.GRU(previous_features,hidden,batch_first=True)
        self.current = nn.Sequential(nn.Linear(current_features,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Dropout(.15),nn.Linear(hidden,3))

    def forward(self, past, current):
        _,state = self.previous(past)
        return self.head(torch.cat((state[-1],self.current(current)),dim=1))
