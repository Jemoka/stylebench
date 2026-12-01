"""Read the Git file deltas for one archive row."""
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.parse import quote_from_bytes

from stylebench.utils import git_output


def _git_path(raw: bytes) -> str:
    """Use ./ plus percent-encoded Git bytes for a path outside UTF-8."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # Git trees cannot contain a literal '.' component, so the marker is unambiguous.
        return "./" + quote_from_bytes(raw)


def iter_file_deltas(folder: Path, parent: str | None, commit: str,
                     read_blob: Callable[[str], bytes]) -> Iterator[dict]:
    """Yield before/after Git entries and changed line ranges. A null parent requests the baseline tree."""
    if parent is None:
        raw = git_output(folder, "ls-tree", "-rz", commit)
        for entry in raw.split(b"\0")[:-1]:
            header, path = entry.split(b"\t", 1)
            mode, _, oid = header.decode("ascii").split()
            after = dict(path=_git_path(path), mode=mode, oid=oid)
            yield dict(before=None, after=after, ranges=_changed_ranges(folder, None, after, read_blob))
        return
    raw = git_output(folder, "diff-tree", "-r", "--no-commit-id", "--raw", "--no-abbrev", "-M",
                     "-z", parent, commit, "--")
    fields = iter(raw.split(b"\0")[:-1])
    for header in fields:
        oldmode, newmode, old, new, status = header[1:].decode("ascii").split()
        src = _git_path(next(fields))
        dst = _git_path(next(fields)) if status.startswith("R") else src
        before = dict(path=src, mode=oldmode, oid=old) if oldmode != "000000" else None
        after = dict(path=dst, mode=newmode, oid=new) if newmode != "000000" else None
        yield dict(before=before, after=after, ranges=_changed_ranges(folder, before, after, read_blob))


_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def _changed_ranges(folder, before, after, read):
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
    patch = git_output(folder, "diff", "--no-color", "--no-ext-diff", "--no-textconv", "-U0", old, new)
    if b"\nBinary files " in patch:
        return None
    ranges = []
    for a, n, b, m in _HUNK.findall(patch):
        n, m = int(n or 1), int(m or 1)
        a, b = int(a) - bool(n), int(b) - bool(m)
        ranges.append([a, a + n, b, b + m])
    return ranges
