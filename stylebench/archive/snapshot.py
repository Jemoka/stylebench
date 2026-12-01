"""Apply commit deltas to a worker's private checkout and parsed C sources."""
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from .syntax import parse_blob


class SnapshotChange(NamedTuple):
    paths: set[str]
    destinations: dict[str, str]
    added_files: bool


class SnapshotFiles:
    """Materialize regular Git blobs for clang and cache syntax independently of filename."""

    def __init__(self, workspace: Path, read: Callable[[str], bytes]):
        self.workspace = workspace
        self.read = read
        self.files = {}
        self.syntax = {}
        self._parse_blob = lru_cache(maxsize=2048)(lambda oid: parse_blob(read(oid)))

    def apply(self, deltas: list[dict]) -> SnapshotChange:
        """Apply a commit's Git deltas and describe which inputs need reanalysis."""
        changes = []
        for delta in deltas:
            before, after = delta["before"], delta["after"]
            if before and after and before["path"] == after["path"] and before["oid"] == after["oid"]:
                if before["mode"].startswith("100") and after["mode"].startswith("100"):
                    continue  # Only the executable bit of a regular file changed.
            changes.append((before, after))
        touched = {f["path"] for change in changes for f in change if f}
        destinations = {a["path"]: b["path"] for a, b in changes if a and b}
        added = False
        for a, b in changes:
            if a and a["mode"].startswith("100"):
                path = self.workspace / a["path"]
                removed = not b or b["path"] != a["path"] or not b["mode"].startswith("100")
                if removed and not a["path"].startswith("./"):
                    path.unlink()
                    while path.parent != self.workspace and not any(path.parent.iterdir()):
                        path.parent.rmdir()
                        path = path.parent
                self.files.pop(a["path"])
                self.syntax.pop(a["path"], None)
        for a, b in changes:
            if not b or not b["mode"].startswith("100"):
                continue
            path = self.workspace / b["path"]
            if not path.is_relative_to(self.workspace) or ".." in Path(b["path"]).parts:
                raise ValueError(f"Unsafe Git path: {b['path']!r}")
            if not b["path"].startswith("./"):
                added |= not path.exists()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.read(b["oid"]))
            self.files[b["path"]] = b
            if path.suffix in (".c", ".h"):
                self.syntax[b["path"]] = self._parse_blob(b["oid"])
        return SnapshotChange(touched, destinations, added)
