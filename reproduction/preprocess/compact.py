"""Translate native resolver events into birth, revision and caller-change observations across shards."""

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json

from stylebench.utils import open_blob_reader


def compact(job):
    """Resolve the changed callers and function-version endpoints for one shard."""
    repo, segment, start, tip, size, raw, dest = job
    target = dest / segment / (tip + ".jsonl.gz")
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial")
    live = {}
    refs = defaultdict(Counter)
    callers = defaultdict(Counter)
    with (
        open_blob_reader(repo) as read,
        gzip.open(raw, "rt") as source,
        gzip.open(temp, "wt", compresslevel=2) as writer,
    ):
        blob = lru_cache(maxsize=128)(read)
        for line in source:
            row = json.loads(line)
            changed = set()
            closed = []
            new = []
            lost = set()
            for event in row["events"]:
                op = event["op"]
                k = event.get("lineage_id")
                if op.startswith("reference_"):
                    c, t = event["enclosing_lineage"], event["target_lineage"]
                    if c and t and event["resolution"] == "resolved":
                        change = 1 if op == "reference_add" else -1
                        refs[c][t] += change
                        callers[t][c] += change
                        assert refs[c][t] >= 0 and callers[t][c] >= 0
                        if not refs[c][t]:
                            del refs[c][t]
                        if not callers[t][c]:
                            del callers[t][c]
                    continue
                old = live.get(k)
                if op in ("delete", "tracking_lost"):
                    if old:
                        closed.append([old[0], False])
                        del live[k]
                    lost.add(k)
                    continue
                if op not in ("introduce", "present_at_start", "revise", "relocate"):
                    continue
                src = event["source"]
                a, b = src["bytes"]
                code = blob(src["blob"])[a:b]
                digest = hashlib.sha256(code).hexdigest()
                token = src["path"] + "\0" + src["name"] + "\0" + digest
                stable = bool(
                    old
                    and old[1]["path"] == src["path"]
                    and old[1]["name"] == src["name"]
                )
                if old and (op == "revise" or (op == "relocate" and old[0] != token)):
                    closed.append([old[0], bool(op == "revise" and stable)])
                live[k] = (token, src)
                if op in ("revise", "introduce"):
                    changed.add(k)
                    new.append((k, old[1] if old else None))
            if row["seq"] == 0:
                assert row["commit"] == start
                continue
            targets = {
                t
                for c in changed
                for t in refs[c]
                if t in live and t not in changed and t not in lost
            }
            ticks = sorted({live[t][0] for t in targets})
            births = []
            for k, previous in new:
                token, src = live[k]
                incoming = sorted(
                    (live[c] for c in callers[k] if c in live),
                    key=lambda s: (s[1]["path"] != src["path"], s[0]),
                )
                outgoing = sorted(
                    (live[t] for t in refs[k] if t in live),
                    key=lambda s: (s[1]["path"] != src["path"], s[0]),
                )
                start_byte, end_byte = src["bytes"]
                source_text = blob(src["blob"])[start_byte:end_byte].decode(
                    errors="replace"
                )
                text_hash = hashlib.sha256(source_text.encode()).hexdigest()
                births.append(
                    dict(
                        token=token,
                        source=src,
                        previous=previous,
                        text_hash=text_hash,
                        callers=len(callers[k]),
                        callees=len(refs[k]),
                        caller_sources=[v for _, v in incoming[:4]],
                        callee_sources=[v for _, v in outgoing[:3]],
                    )
                )
            out = dict(
                commit=row["commit"],
                date=row["committed_at"],
                closed=closed,
                ticks=ticks,
                births=births,
            )
            print(json.dumps(out, separators=(",", ":")), file=writer)
    assert row["commit"] == tip and row["seq"] == int(size)
    temp.replace(target)
    return target
