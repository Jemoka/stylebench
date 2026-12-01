"""Replay one repository at a time within each worker, emitting bounded commit batches."""
import os
import platform
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from .bindings import Bindings
from .history import RepositoryHistory, blob_reader, changed_files, changed_ranges, git
from .lineages import advance, identity
from .syntax import parse_blob


def manifest(history):
    data = dict(schema_version=1, repo=history.repo, tip=history.tip, start=history.start,
                cutoff=history.tip, traversal="first-parent, inclusive", range_units="zero-based half-open lines",
                anchor_units="zero-based half-open bytes", languages={"c": [".c", ".h"]},
                lineage_matching="unique path/name across Git renames, then exact source, then same-file body",
                parser={"tree-sitter": version("tree-sitter"), "tree-sitter-c": version("tree-sitter-c")},
                resolver={"libclang": version("libclang"), "host": [platform.system(), platform.machine()],
                          "args": ["-x", "c", "-std=gnu11", "-I<root>"],
                          "units": "regular .c and .h files; regular tracked files available as includes"},
                git_object_format=git(history.folder, "rev-parse", "--show-object-format").decode().strip())
    data["archive_id"] = identity(data)
    return data


class SnapshotFiles:
    """Materialize regular Git blobs for clang and cache syntax independently of filename."""
    def __init__(self, workspace, read):
        self.workspace = workspace
        self.read = read
        self.files = {}
        self.syntax = {}
        self.parsed = lru_cache(maxsize=2048)(lambda oid: parse_blob(read(oid)))

    def apply(self, changes):
        changes = [(a, b) for a, b in changes if not (a and b and a["path"] == b["path"]
                   and a["oid"] == b["oid"] and a["mode"].startswith("100") and b["mode"].startswith("100"))]
        touched = {f["path"] for change in changes for f in change if f}
        destinations = {a["path"]: b["path"] for a, b in changes if a and b}
        added = False
        for a, b in changes:
            if a and a["mode"].startswith("100"):
                path = self.workspace / a["path"]
                if not b or b["path"] != a["path"] or not b["mode"].startswith("100"):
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
            added |= not path.exists()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.read(b["oid"]))
            self.files[b["path"]] = b
            if path.suffix in (".c", ".h"):
                self.syntax[b["path"]] = self.parsed(b["oid"])
        return touched, destinations, added


def rows(history):
    archive_id = manifest(history)["archive_id"]
    with TemporaryDirectory(prefix="stylebench-ingest-") as directory, blob_reader(history.folder) as read:
        workspace = Path(directory).resolve()
        bindings = Bindings(workspace)
        snapshot = SnapshotFiles(workspace, read)
        files, syntax = snapshot.files, snapshot.syntax
        versions, refs = {}, {}

        for seq, (sha, tree, date, parents) in enumerate(history.commits()):
            parent = parents[0] if seq else None
            changes = list(changed_files(history.folder, parent, sha))
            diff = [dict(before=a, after=b, ranges=changed_ranges(history.folder, a, b, read)) for a, b in changes]
            touched, destinations, added = snapshot.apply(changes)
            old = {loc: v for loc, v in versions.items() if loc[0] in touched}
            new = {(p, d.start): d for p in touched if p in syntax for d in syntax[p][0]}
            damaged = {p for p in touched if p in syntax and syntax[p][2]}
            damaged.update(b["path"] for a, b in changes if a and b and b["path"] not in syntax)
            successors, events = advance(history.repo, sha, seq == 0, files, old, new, destinations, damaged)
            for loc in old:
                del versions[loc]
            versions.update(successors)
            bindings.update(touched, files, added)
            current = bindings.references(files, syntax, versions) if touched else refs
            for op, graph, other in (("reference_remove", refs, current), ("reference_add", current, refs)):
                events.extend(dict(op=op, **graph[k]) for k in sorted(graph) if graph[k] != other.get(k))
            refs = current
            yield dict(archive_id=archive_id, repo=history.repo, commit=sha, tree=tree, parents=parents, committed_at=date, seq=seq,
                       baseline=seq == 0, files=diff, events=events,
                       coverage=dict(parse_errors=sorted(p for p, data in syntax.items() if data[2]),
                                     resolver_errors=[dict(unit=p, severity=level, message=message)
                                                      for p, data in sorted(bindings.units.items())
                                                      for level, message in data[3]]))


def ingest(folders: Iterable[str | os.PathLike | RepositoryHistory], parallelism: int = 1,
           *, batch_size: int = 32) -> Iterator[list[dict]]:
    """Yield JSON-serializable commit rows in repository-local first-parent order.

    Each list contains up to batch_size consecutive commits from one pinned folder.
    Parallel folders may interleave. Closing the iterator releases private scratch
    space. Pass RepositoryHistory.pin(...) for a named or bounded commit interval.
    """
    if parallelism < 1 or batch_size < 1:
        raise ValueError("parallelism and batch_size must be positive")
    histories = [f if isinstance(f, RepositoryHistory) else RepositoryHistory.pin(f) for f in folders]
    if len({h.repo for h in histories}) != len(histories):
        raise ValueError("repository names must be distinct")
    pending = iter(histories)
    active = {}
    with ThreadPoolExecutor(max_workers=parallelism) as workers:
        try:
            while True:
                while len(active) < parallelism:
                    history = next(pending, None)
                    if history is None:
                        break
                    stream = rows(history)
                    batches = batched(stream, batch_size)
                    active[workers.submit(next, batches, None)] = stream, batches
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    stream, batches = active[future]
                    batch = future.result()
                    del active[future]
                    if batch is not None:
                        active[workers.submit(next, batches, None)] = stream, batches
                        yield list(batch)
        finally:
            for future in active:
                future.cancel()
            wait(active)
            for stream, _ in active.values():
                stream.close()
