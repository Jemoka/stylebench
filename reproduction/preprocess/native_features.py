"""Build source and revealed-history features identically for FFmpeg and transferred repositories."""

from hashlib import blake2b
from pathlib import PurePosixPath
import re

import numpy as np


def source_features(cohort, encoder):
    """Combine graph metadata and stable lexical hashes for each incoming version."""
    graph = cohort.graph
    # Four legacy graph columns contain realized predecessor lengths. Keep them out of the source control.
    static = np.column_stack((graph[:, :10], graph[:, 14:]))
    lexical = np.zeros((len(cohort.rows), 48), np.float32)
    for i, r in enumerate(cohort.rows):
        for field, text in (
            ("edit", r["subject"]),
            ("name", r["name"]),
            ("path", str(PurePosixPath(r["path"]).parent)),
        ):
            for word in set(re.findall(r"[a-z]{2,}", text.lower())):
                h = int.from_bytes(
                    blake2b((field + " " + word).encode(), digest_size=4).digest(),
                    "big",
                )
                lexical[i, h % 48] += 1 if (h // 48) % 2 else -1
    parts = [static, lexical]
    if encoder:
        v = np.load(cohort.root / "inputs/semantic.npy", mmap_mode="r")
        transform = (
            np.random.default_rng(31).normal(size=(v.shape[1], 96)).astype(np.float32)
        )
        encoded = np.empty((len(v), 96), np.float32)
        for i in range(0, len(v), 2048):
            batch = v[i : i + 2048].astype(np.float32)
            encoded[i : i + 2048] = (
                batch / np.maximum(1e-8, np.linalg.norm(batch, axis=1, keepdims=True))
            ) @ transform
        parts.append(encoded)
    return np.column_stack(parts).astype(np.float32)
