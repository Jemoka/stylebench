"""Align a newly encoded native trajectory with the numeric rows used by the paper."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from native_features import source_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", help="Name of the directory under data/refit")
    parser.add_argument(
        "replay", type=Path, help="Replay directory containing inputs/semantic.npy"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data/refit" / args.trajectory
    if not (data / "history.npz").is_file():
        parser.error(f"Unknown trajectory {args.trajectory}")
    with np.load(data / "history.npz") as z:
        index = z["index"]
    path = args.replay / "inputs"
    with gzip.open(path / "index.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    metadata = source_features(
        SimpleNamespace(rows=rows, graph=np.load(path / "graph.npy", mmap_mode="r")),
        False,
    )
    semantic = np.load(path / "semantic.npy", mmap_mode="r")
    if (
        len(semantic) != len(rows)
        or semantic.shape[1] != 1024
        or index.max() >= len(rows)
    ):
        parser.error(
            "Input rows differ from the pinned trajectory or the encoder has the wrong dimension"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    for start in range(0, len(index), 3000):
        ids = index[start : start + 3000]
        v = semantic[ids].astype(np.float32)
        v /= np.maximum(1e-8, np.linalg.norm(v, axis=1, keepdims=True))
        features = np.column_stack((metadata[ids], v))
        np.savez_compressed(
            args.output / f"features-{start:05d}.npz", features=features
        )
