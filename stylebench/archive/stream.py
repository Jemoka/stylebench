"""Schedule bounded commit batches across independent repositories."""
import os
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import batched

from .history import iter_commit_rows
from .repository import RepositoryHistory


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
    if not histories:
        return
    repo_workers = min(parallelism, len(histories))
    unit_workers = parallelism // repo_workers
    pending = iter(histories)
    active = {}
    with ThreadPoolExecutor(max_workers=repo_workers) as workers:
        try:
            while True:
                while len(active) < repo_workers:
                    history = next(pending, None)
                    if history is None:
                        break
                    stream = iter_commit_rows(history, parallelism=unit_workers)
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
