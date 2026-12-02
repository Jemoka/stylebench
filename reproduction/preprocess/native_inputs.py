"""Build code and activity inputs from native Git snapshots without reading any outcome stream."""

from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from stylebench.utils import open_blob_reader

corpus = Path(sys.argv[1])
repo = Path(sys.argv[2])
dest = Path(sys.argv[3])
dest.mkdir(exist_ok=False, parents=True)
tips = sys.argv[4:] or ["HEAD"]
log = subprocess.Popen(
    ["git", "-C", repo, "log", "--format=%H%x09%ae%x09%s", *tips],
    stdout=subprocess.PIPE,
)
commits = {}
for line in log.stdout:
    fields = line.decode(errors="replace").rstrip("\n").split("\t", 2)
    if len(fields) == 3:
        commits[fields[0]] = fields[1:]
assert log.wait() == 0
meta = []
history = defaultdict(list)
count = 0
with (
    open_blob_reader(repo) as read,
    gzip.open(corpus / "entries.jsonl.gz", "rt") as source,
    gzip.open(dest / "texts.jsonl.gz", "wt", compresslevel=2) as texts,
    gzip.open(dest / "index.jsonl.gz", "wt", compresslevel=2) as ix,
):
    blob = lru_cache(maxsize=128)(read)

    def source_of(src):
        if not src:
            return ""
        a, b = src["bytes"]
        return blob(src["blob"])[a:b].decode(errors="replace")

    for line in source:
        r = json.loads(line)
        assert r["index"] == count
        count += 1
        src = r["source"]
        code = source_of(src)
        prev = source_of(r["previous"])
        site = (r["segment"], src["path"], src["name"])
        author, sub = commits[r["start"]]
        before = prev.splitlines()
        after = code.splitlines()
        diff = SequenceMatcher(None, before, after, autojunk=True)
        removed = []
        added = []
        for op, a, b, c, d in diff.get_opcodes():
            if op != "equal":
                removed.extend(before[a:b])
                added.extend(after[c:d])
        caller = []
        for v in r["caller_sources"]:
            lines = source_of(v).splitlines()
            hit = next((i for i, l in enumerate(lines) if src["name"] in l), 0)
            caller.append(
                v["path"]
                + " "
                + v["name"]
                + "\n"
                + "\n".join(lines[max(0, hit - 2) : hit + 3])[:400]
            )
        callee = [
            v["path"]
            + " "
            + v["name"]
            + " "
            + source_of(v).split("{", 1)[0].strip()[:160]
            for v in r["callee_sources"]
        ]
        recent = history[site][-3:]
        text = "\n".join(
            [
                f"Location: {src['path']} {src['name']}",
                f"Commit: {sub}",
                "Previous edits: " + " | ".join(recent)[:300],
                "Removed: " + "\n".join(removed)[:1200],
                "Added: " + "\n".join(added)[:1200],
                "Callers: " + "\n".join(caller)[:1400],
                "Callees: " + "\n".join(callee)[:500],
                "Current function: " + code[:3500],
            ]
        )
        history[site].append(sub)
        if len(history[site]) > 3:
            del history[site][0]
        old = [q[1] for q in r["history"]]
        features = [
            r["callers"],
            r["callees"],
            len(code),
            len(after),
            len(added),
            len(removed),
            src["bytes"][0] / max(1, len(blob(src["blob"]))),
            len(re.findall(r"\b(?:if|while|for|case)\b|&&|\|\|", code)),
            r["changes_in_commit"],
            r["caller_ticks_in_commit"],
            len(old),
            old[-1] if old else 0,
            np.mean(old[-4:]) if old else 0,
            np.median(old) if old else 0,
            *r["activity"],
        ]
        meta.append(features)
        key = {
            k: r[k]
            for k in (
                "index",
                "segment",
                "born",
                "start",
                "year",
                "overlap",
                "token",
                "history",
            )
        }
        key.update(
            path=src["path"],
            name=src["name"],
            callers=r["callers"],
            author=author,
            subject=sub,
            text_hash=hashlib.sha256(code.encode()).hexdigest(),
        )
        print(json.dumps(key, separators=(",", ":")), file=ix)
        print(
            json.dumps(dict(index=r["index"], change=text), separators=(",", ":")),
            file=texts,
        )
        if count % 10000 == 0:
            print(count, flush=True)
np.save(dest / "graph.npy", np.log1p(meta).astype("float32"))
print("entries", count, "features", len(meta[0]) if meta else 0, flush=True)
