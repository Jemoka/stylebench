"""Recover caller-changing commits for previously verified function lifetimes."""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

from tree_sitter import Parser

from stylebench.ast import Hunk, Scope
from stylebench.diff import Diff
from stylebench.lsp.c import CUsageProvider
from stylebench.parse import parse
from stylebench.utils import EXT_TO_LANGUAGE


class CommitHistory:
    """First-parent order and a monotone timestamp for calendar exposure."""

    def __init__(self, repo, first, last):
        log = subprocess.check_output(
            ["git", "log", "--first-parent", "--reverse", "--format=%H %ct", f"{first}^..{last}"],
            cwd=repo, text=True)
        self.commits, timestamps = zip(*(line.split() for line in log.splitlines()), strict=True)
        if (self.commits[0], self.commits[-1]) != (first, last):
            raise ValueError("FFmpeg window differs from the pinned history")
        raw = list(map(int, timestamps))
        self.time = dict(zip(self.commits, accumulate(raw, max), strict=True))
        self.index = {sha: i for i, sha in enumerate(self.commits)}
        self.adjusted = sum(self.time[sha] != t for sha, t in zip(self.commits, raw, strict=True))


class VersionTrace:
    def __init__(self, row, repo, history):
        self.row = row
        source = subprocess.check_output(["git", "cat-file", "blob", row["start"] + ":" + row["path"]], cwd=repo)
        parser = Parser(EXT_TO_LANGUAGE[".c"])
        node = parser.parse(source).root_node.named_descendant_for_byte_range(row["byte"], row["byte"])
        while node and node.type != "function_definition":
            node = node.parent
        if not node or node.start_byte != row["byte"] or node.text.decode(errors="replace") != row["code"]:
            raise ValueError(f"Entry no longer matches at {row['start']}:{row['path']}")
        name = node.child_by_field_name("declarator")
        while name and name.type != "identifier":
            name = name.child_by_field_name("declarator")
        self.name = name.text.decode() if name else ""
        self.hunk = Hunk(scope=Scope.FUNCTION, code=node.text.decode(errors="surrogateescape"), repo=repo,
                         path=row["path"], revision=row["start"], start_byte=node.start_byte, end_byte=node.end_byte)
        self.begin = history.index[row["start"]] + 1
        self.stop = history.index[row["end"]] if row["end"] else history.index[row["cutoff"]] + 1
        self.ticks = []

    def matches(self, callee):
        pin = Diff(self.hunk.repo, self.hunk.revision, callee.revision).repin(self.hunk)
        return pin is not None and (pin.path, pin.start_byte, pin.end_byte) == (
            callee.path, callee.start_byte, callee.end_byte)


def replay(repo, history, versions, *, exhaustive=False):
    """Use the miner's parser and resolved calls; fall back for indirect spellings."""
    with CUsageProvider(repo) as provider:
        for index in range(min(v.begin for v in versions), max(v.stop for v in versions)):
            active = [v for v in versions if v.begin <= index < v.stop]
            if not active:
                continue
            commit = history.commits[index]
            targets = defaultdict(list)
            for version in active:
                targets[version.hunk.code].append(version)
            names = {v.name for v in active}
            spelling = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")\b")
            changed = { (h.path, h.start_byte, h.end_byte): h
                        for group in parse(commit, repo, granularity="function") for h in group
                        if Path(h.path).suffix in {".c", ".h"} }
            found = set()
            for caller in changed.values():
                if not exhaustive and not spelling.search(caller.code):
                    continue
                for callee in provider.provide(caller):
                    for v in targets.get(callee.code, ()):
                        if v not in found and v.matches(callee):
                            found.add(v)
            for v in found:
                v.ticks.append(commit)
            if index % 250 == 0:
                print(f"{index}/{len(history.commits)} commits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "cohort", "repo", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.study.read_text())
    rows = [json.loads(line) for line in args.cohort.read_text().splitlines()]
    repo = args.repo.resolve()
    history = CommitHistory(repo, *cfg["windows"][args.cohort.stem])
    traces = [VersionTrace(row, repo, history) for row in rows]
    replay(repo, history, traces)
    missing = [v for v in traces if len(v.ticks) < v.row["ticks"]]
    if missing:
        print(f"Exhaustive resolution for {len(missing)} versions", flush=True)
        for v in missing:
            v.ticks.clear()
        replay(repo, history, missing, exhaustive=True)
    result = []
    for v in traces:
        r = v.row
        if len(v.ticks) != r["ticks"]:
            raise ValueError(f"Replay count mismatch: {r['start']} {r['path']}:{r['byte']} {len(v.ticks)} vs {r['ticks']}")
        end = r["end"] or r["cutoff"]
        if r["end"] and not r["observed_change"]:
            end = history.commits[history.index[end] - 1]
        assert all(v.begin <= history.index[t] < v.stop for t in v.ticks)
        result.append(dict(year=r["year"], path=r["path"], start=r["start"], byte=r["byte"], end=end,
                           observed_change=r["observed_change"], end_time=history.time[end],
                           ticks=v.ticks, times=[history.time[t] for t in v.ticks]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix(".tmp")
    stage.write_text(json.dumps(dict(rows=result, adjusted_timestamps=history.adjusted), indent=2)+"\n")
    stage.replace(args.output)
