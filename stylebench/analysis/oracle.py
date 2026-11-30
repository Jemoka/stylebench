"""Identify archived FFmpeg function versions by their name at their entry snapshot."""
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

from stylebench.analysis.revision import RevisionVerifier
from stylebench.ast import Hunk, Scope
from stylebench.utils import read_blobs


class OracleCohort:
    def __init__(self, config_path: Path, repo: Path):
        self.config = json.loads(config_path.read_text())
        self.rows = []
        self.counts = {}
        verifier = RevisionVerifier()
        keys = set()
        for year, spec in sorted(self.config["cohorts"].items()):
            path = config_path.parent / spec["path"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"Changed cohort: {path}")
            commits = subprocess.check_output(
                ["git", "rev-list", "--first-parent", "--reverse", f"{spec['first']}^..{spec['cutoff']}"],
                cwd=repo, text=True).splitlines()
            if not commits or commits[0] != spec["first"] or commits[-1] != spec["cutoff"]:
                raise ValueError(f"Invalid annual first-parent window: {year}")
            order = {commit: i for i, commit in enumerate(commits)}
            counts = Counter()
            snapshots = defaultdict(list)
            for row in map(json.loads, data.splitlines()):
                if row["year"] != int(year) or row["cutoff"] != spec["cutoff"]:
                    raise ValueError(f"Wrong observation window: {path}")
                counts["entered"] += 1
                if row["ticks"] < self.config["landmark"] or row["callers"] < self.config["min_callers"]:
                    continue
                counts["eligible"] += 1
                if row["start"] not in order or (row["end"] is not None and
                        order.get(row["end"], -1) <= order[row["start"]]):
                    raise ValueError(f"Lifetime outside the pinned {year} window: {row['start']}")
                if row.get("observed_change") and not row["end"]:
                    raise ValueError(f"Confirmed kill lacks a revision: {row['start']}")
                key = (row["start"], row["path"], row["byte"])
                if key in keys:
                    raise ValueError(f"Repeated entry: {key}")
                keys.add(key)
                snapshots[f"{key[0]}:{key[1]}".encode()].append(row)
            for batch in batched(snapshots, 32):
                for blob, source in read_blobs(repo, batch).items():
                    root = verifier.parser.parse(source).root_node
                    names = {nodes[0].start_byte: name for name, nodes in verifier.named_definitions(root).items()
                             if len(nodes) == 1}
                    for row in snapshots[blob]:
                        start = row["byte"]
                        node = root.named_descendant_for_byte_range(start, start)
                        while node is not None and node.type != "function_definition":
                            node = node.parent
                        if node is None or node.start_byte != start or node.text.decode(errors="replace") != row["code"]:
                            raise ValueError(f"Entry does not match archived source: {blob!r} at {start}")
                        if start not in names:
                            counts["ambiguous_name"] += 1
                            continue
                        row["name"] = names[start].decode()
                        if "observed_change" not in row:
                            row["observed_change"] = False
                            if row["end"]:
                                hunk = Hunk(repo=repo, revision=row["start"], path=row["path"], scope=Scope.FUNCTION,
                                            code=node.text.decode(errors="surrogateescape"),
                                            start_byte=start, end_byte=node.end_byte)
                                row["observed_change"] = verifier(hunk, row["end"])
                        counts["named"] += 1
                        counts["confirmed_kills" if row["observed_change"] else "censored"] += 1
                        self.rows.append(row)
            self.counts[year] = dict(counts)
