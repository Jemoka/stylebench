"""Frozen causal-code-model embeddings of entry-time text, with bounded GPU batches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class CodeEmbedding:
    def __init__(self, snapshot: Path, limit: int, budget: int):
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                               dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.limit = limit
        self.budget = budget

    @torch.inference_mode()
    def __call__(self, texts: list[str], output: Path):
        tokens = self.tokenizer(texts, padding=False, truncation=True, max_length=self.limit,
                                return_attention_mask=False)["input_ids"]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        width = self.model.config.hidden_size
        vectors = np.lib.format.open_memmap(output, mode="w+", dtype=np.float16, shape=(len(tokens), 2, width))
        done = 0
        while done < len(order):
            stop = done + 1
            while stop < len(order) and (stop - done + 1) * len(tokens[order[stop]]) <= self.budget:
                stop += 1
            batch = order[done:stop]
            inputs = self.tokenizer.pad({"input_ids": [tokens[i] for i in batch]}, padding=True,
                                        return_tensors="pt").to("cuda")
            hidden = self.model(**inputs, use_cache=False).last_hidden_state.float()
            mask = inputs.attention_mask
            mean = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            # The tokenizer is right-padded. Take the final real token from each sequence.
            last = hidden[torch.arange(len(batch), device="cuda"), mask.sum(1) - 1]
            vectors[batch] = torch.stack((mean, last), dim=1).cpu().numpy()
            if done // 256 != stop // 256 or stop == len(order):
                vectors.flush()
                print(f"Encoded {stop}/{len(order)}; longest sequence {mask.shape[1]}", flush=True)
            done = stop


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("entries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=768)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--view", choices=("source", "change"), default="source")
    args = parser.parse_args()
    rows = [json.loads(x) for x in args.entries.open()]
    if args.view == "source":
        texts = [f'{r["path"]}\n{r["code"]}\n{r["before"]}\n{r["after"]}' for r in rows]
    else:
        texts = [r["change"] for r in rows]
    engine = CodeEmbedding(args.snapshot, args.limit, args.budget)
    engine.tokenizer.padding_side = "right"
    engine(texts, args.output)
