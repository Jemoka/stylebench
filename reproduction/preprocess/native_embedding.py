"""Cache frozen Qwen edit-and-caller embeddings by exact input text across independent replays."""

import argparse
from hashlib import sha256
from pathlib import Path
import sqlite3

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import gzip
import json


def records(path):
    """Stream the aligned entry and text records without loading the corpus into memory."""
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model", type=Path)
p.add_argument("root", type=Path)
p.add_argument("cache", type=Path)
p.add_argument("--budget", type=int, default=1152)
p.add_argument("--limit", type=int, default=640)
args = p.parse_args()
root = args.root / "inputs"
out = root / "semantic.npy"
if out.exists():
    raise FileExistsError(out)
rows = list(records(root / "index.jsonl.gz"))
torch.manual_seed(31)
encoder = (
    AutoModel.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    .to("cuda")
    .eval()
)
tok = AutoTokenizer.from_pretrained(
    args.model, local_files_only=True, padding_side="right"
)
width = encoder.config.hidden_size
partial = root / "semantic.partial.npy"
vectors = np.lib.format.open_memmap(
    partial, mode="w+", dtype="float16", shape=(len(rows), width)
)
settings = f"{args.model.name}:{args.limit}:last-token-v1:".encode()
store = sqlite3.connect(args.cache, timeout=120)
store.execute("PRAGMA journal_mode=WAL")
store.execute(
    "CREATE TABLE IF NOT EXISTS embeddings (hash BLOB PRIMARY KEY, vector BLOB NOT NULL)"
)
iterator = iter(records(root / "texts.jsonl.gz"))
new = 0
with torch.inference_mode():
    for left in range(0, len(rows), 512):
        pending = {}
        for i in range(left, min(left + 512, len(rows))):
            text = next(iterator)
            if text["index"] != i:
                raise ValueError("Text and source identities disagree")
            if rows[i]["callers"] == 0:
                vectors[i] = 0
                continue
            body = text["change"]
            key = sha256(settings + body.encode()).digest()
            saved = store.execute(
                "SELECT vector FROM embeddings WHERE hash=?", (key,)
            ).fetchone()
            if saved:
                vectors[i] = np.frombuffer(saved[0], dtype="float16")
            elif key in pending:
                pending[key][1].append(i)
            else:
                pending[key] = (body, [i])
        if pending:
            keys = list(pending)
            tokens = tok(
                [pending[k][0] for k in keys],
                truncation=True,
                max_length=args.limit,
                return_attention_mask=False,
            )["input_ids"]
            order = sorted(range(len(keys)), key=lambda j: len(tokens[j]))
            at = 0
            while at < len(order):
                end = at + 1
                while (
                    end < len(order)
                    and (end - at + 1) * len(tokens[order[end]]) <= args.budget
                ):
                    end += 1
                ix = order[at:end]
                inputs = tok.pad(
                    {"input_ids": [tokens[j] for j in ix]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                hidden = encoder(**inputs, use_cache=False).last_hidden_state
                last = (
                    hidden[
                        torch.arange(len(ix), device="cuda"),
                        inputs.attention_mask.sum(1) - 1,
                    ]
                    .half()
                    .cpu()
                    .numpy()
                )
                for j, v in zip(ix, last):
                    key = keys[j]
                    for i in pending[key][1]:
                        vectors[i] = v
                store.executemany(
                    "INSERT OR IGNORE INTO embeddings VALUES (?,?)",
                    [(keys[j], v.tobytes()) for j, v in zip(ix, last)],
                )
                store.commit()
                at = end
            new += len(pending)
        if left % 4096 == 0:
            print(left, len(rows), "new context vectors", new, flush=True)
    if next(iterator, None) is not None:
        raise ValueError("Unexpected surplus text rows")
vectors.flush()
partial.replace(out)
print("Finished", len(rows), "entries", new, "uncached contexts", flush=True)
