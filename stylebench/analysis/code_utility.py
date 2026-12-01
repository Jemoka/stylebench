"""Fit one survival utility per code version with low-rank attention updates."""
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel


class CodeUtility(nn.Module):
    def __init__(self, snapshot: Path, layers: int, rank: int, projection_type):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").requires_grad_(False)
        for block in self.encoder.layers[-layers:]:
            for name in ("q_proj", "v_proj"):
                projection = getattr(block.self_attn,name)
                adapter = projection_type(projection,rank,2*rank)
                setattr(block.self_attn,name,adapter)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight,std=.005)
        nn.init.zeros_(self.head.bias)

    def forward(self, input_ids, attention_mask):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                  use_cache=False).last_hidden_state
        pooled = (hidden.float()*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True)
        return self.head(torch.nn.functional.layer_norm(pooled,(pooled.shape[-1],))).squeeze(1)
