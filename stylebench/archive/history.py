"""Replay one repository with iter_commit_rows(RepositoryHistory.pin(folder))."""
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from stylebench.utils import open_blob_reader
from .bindings import CallResolver
from .file_deltas import iter_file_deltas
from .lineages import advance_lineages
from .manifest import manifest
from .repository import RepositoryHistory
from .snapshot import SnapshotFiles


def iter_commit_rows(history: RepositoryHistory, *, parallelism: int = 1) -> Iterator[dict]:
    """Yield one JSON-serializable row per commit, materializing the baseline on the first row."""
    archive_id = manifest(history)["archive_id"]
    with (
        TemporaryDirectory(prefix="stylebench-ingest-") as directory,
        open_blob_reader(history.folder) as read,
        ThreadPoolExecutor(max_workers=parallelism) as workers,
    ):
        workspace = Path(directory).resolve()
        snapshot = SnapshotFiles(workspace, read)
        map_units = partial(workers.map, buffersize=parallelism) if parallelism > 1 else map
        resolver = CallResolver(workspace, map_units=map_units)
        versions, references = {}, {}

        for seq, (commit, tree, date, parents) in enumerate(history.commits()):
            baseline = seq == 0
            parent = None if baseline else parents[0]
            files = list(iter_file_deltas(history.folder, parent, commit, read))
            change = snapshot.apply(files)
            events = advance_lineages(versions, history.repo, commit, snapshot, change, baseline=baseline)
            if change.paths:
                current = resolver.resolve(snapshot, versions, change)
                for op, graph, other in (("reference_remove", references, current), ("reference_add", current, references)):
                    events.extend(dict(op=op, **graph[k]) for k in sorted(graph) if graph[k] != other.get(k))
                references = current
            yield dict(archive_id=archive_id, repo=history.repo, commit=commit, tree=tree, parents=parents,
                       committed_at=date, seq=seq, baseline=baseline, files=files, events=events,
                       coverage=dict(parse_errors=sorted(p for p, blob in snapshot.syntax.items() if blob.has_errors),
                                     resolver_errors=resolver.diagnostics))
