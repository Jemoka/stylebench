"""Pinned Git inputs and first-parent file deltas."""
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from stylebench.utils import resolve_revision


def git(folder, *args):
    return subprocess.check_output(["git", *args], cwd=folder)


@dataclass(frozen=True)
class RepositoryHistory:
    """A named first-parent interval. By default ingest visits the root through HEAD."""
    folder: Path
    repo: str
    tip: str
    start: str

    @classmethod
    def pin(cls, folder, *, name=None, tip="HEAD", start=None):
        folder = Path(folder).resolve(strict=True)
        if git(folder, "rev-parse", "--is-shallow-repository").strip() == b"true":
            raise ValueError(f"Complete Git history required: {folder}")
        tip = resolve_revision(folder, tip)
        root = git(folder, "rev-list", "--first-parent", "--max-parents=0", tip).decode().strip()
        if not name:
            remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=folder,
                                    capture_output=True, text=True).stdout.strip()
            match = re.fullmatch(r"(?:git@github\.com:|https?://(?:[^/@]+@)?github\.com/|ssh://git@github\.com/)([^?#]+)", remote)
            name = match[1].removesuffix(".git") if match else f"{folder.name}@{root}"
        start = resolve_revision(folder, start) if start else root
        return cls(folder, name, tip, start)

    def commits(self):
        args = ["git", "log", "--first-parent", "--reverse", "--format=%H %T %ct %P", self.tip, "--"]
        with subprocess.Popen(args, cwd=self.folder, stdout=subprocess.PIPE) as process:
            started = False
            try:
                for line in process.stdout:
                    sha, tree, timestamp, *parents = line.decode("ascii").split()
                    started |= sha == self.start
                    if started:
                        yield sha, tree, datetime.fromtimestamp(int(timestamp), UTC).isoformat(), parents
                if process.wait():
                    raise RuntimeError("git log failed")
                if not started:
                    raise ValueError("start is outside the pinned first-parent chain")
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.terminate()


def changed_files(folder, parent, commit):
    if parent is None:
        raw = git(folder, "ls-tree", "-rz", commit)
        for entry in raw.split(b"\0")[:-1]:
            header, path = entry.split(b"\t", 1)
            mode, _, oid = header.decode("ascii").split()
            yield None, dict(path=os.fsdecode(path), mode=mode, oid=oid)
        return
    raw = git(folder, "diff-tree", "-r", "--no-commit-id", "--raw", "--no-abbrev", "-M",
              "-z", parent, commit, "--")
    fields = iter(raw.split(b"\0")[:-1])
    for header in fields:
        oldmode, newmode, old, new, status = header[1:].decode("ascii").split()
        src = os.fsdecode(next(fields))
        dst = os.fsdecode(next(fields)) if status.startswith("R") else src
        yield (dict(path=src, mode=oldmode, oid=old) if oldmode != "000000" else None,
               dict(path=dst, mode=newmode, oid=new) if newmode != "000000" else None)


@contextmanager
def blob_reader(folder):
    """Keep one Git process for exact-length object reads across the history."""
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=folder, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        def read(oid):
            process.stdin.write(oid.encode("ascii") + b"\n")
            process.stdin.flush()
            header = process.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
                raise ValueError(f"Expected a Git blob for {oid}")
            size = int(header[2])
            data = process.stdout.read(size)
            if len(data) != size or process.stdout.read(1) != b"\n":
                raise IOError(f"Incomplete blob {oid}")
            return data
        try:
            yield read
        finally:
            process.stdin.close()
            process.stdout.close()


HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def changed_ranges(folder, before, after, read):
    """Zero-based half-open line ranges for both sides; binary and gitlink deltas have no line ranges."""
    if any(f and f["mode"] == "160000" for f in (before, after)):
        return None
    if before is None or after is None:
        data = read((before or after)["oid"])
        if b"\0" in data[:8000]:
            return None
        lines = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
        return [[0, lines if before else 0, 0, lines if after else 0]] if lines else []
    old, new = before["oid"], after["oid"]
    if old == new:
        return []
    patch = git(folder, "diff", "--no-color", "--no-ext-diff", "--no-textconv", "-U0", old, new)
    if b"\nBinary files " in patch:
        return None
    ranges = []
    for a, n, b, m in HUNK.findall(patch):
        n, m = int(n or 1), int(m or 1)
        a, b = int(a) - bool(n), int(b) - bool(m)
        ranges.append([a, a + n, b, b + m])
    return ranges
