"""Run `uv run python scratchpad.py` with clangd on PATH to mine FFmpeg's first 40 commits."""

import json
from pathlib import Path

from stylebench.survival import survival
from stylebench.utils import resolve_revision

data = Path(__file__).resolve().parent / "data"
repo = data / "repos" / "FFmpeg"
k = 40
stop = resolve_revision(repo, "bbc0d0c1fe")
start = resolve_revision(repo, f"{stop}~{k - 1}")  # Both endpoints count.

# One JSONL file per window. Each complete line is readable while the scan is running.
output = data / "survival" / "ffmpeg"
output.mkdir(parents=True, exist_ok=True)
with (output / f"{start[:10]}..{stop[:10]}.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
    # Discover changed C function hunks as they enter this single history walk.
    for record in survival(None, start, stop, repo=repo, lang="c", tqdm=True):
        if record.number >= 1:  # A later commit changed a caller while this body survived.
            row = record.model_dump(mode="json")
            row["window_end"] = stop  # When end is null, number is the exposure observed so far.
            print(json.dumps(row), file=stream)
