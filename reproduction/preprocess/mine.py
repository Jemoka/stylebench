"""Mine branch event shards with an exact Git snapshot at each shard boundary."""

import gzip
import json
import time

from stylebench.archive.history import iter_commit_rows
from stylebench.archive.repository import RepositoryHistory


def mine(job):
    """Replay a pinned Git interval, emitting one row per first-parent commit."""
    repo, group, prior, tip, size, out = job
    shard = out / group / (tip + ".jsonl.gz")
    shard.parent.mkdir(parents=True, exist_ok=True)
    if shard.exists():
        return str(shard)
    temp = shard.with_suffix(".partial")
    progress = shard.with_suffix(".progress")
    writer = RepositoryHistory.pin(repo, name="FFmpeg/FFmpeg", start=prior, tip=tip)
    stamp = time.monotonic()
    with gzip.open(temp, "wt", compresslevel=2, encoding="utf-8") as stream:
        for row in iter_commit_rows(writer):
            record = {k: row[k] for k in ("seq", "commit", "committed_at", "events")}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            if row["seq"] % 10 == 0:
                progress.write_text(
                    json.dumps(
                        dict(
                            done=row["seq"],
                            total=size,
                            elapsed=time.monotonic() - stamp,
                        )
                    )
                    + "\n"
                )
    assert row["commit"] == tip and row["seq"] == size
    temp.replace(shard)
    progress.write_text(
        json.dumps(dict(done=size, total=size, elapsed=time.monotonic() - stamp)) + "\n"
    )
    print(group[:10], tip[:10], size, round(time.monotonic() - stamp), flush=True)
    return str(shard)
