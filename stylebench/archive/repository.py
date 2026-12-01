"""Pin a repository with RepositoryHistory.pin() and walk its first-parent commits()."""
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from stylebench.utils import git_output, resolve_revision


@dataclass(frozen=True)
class RepositoryHistory:
    """A named first-parent interval. By default ingest visits the root through HEAD."""
    folder: Path
    repo: str
    tip: str
    start: str

    @classmethod
    def pin(cls, folder: str | os.PathLike, *, name: str | None = None,
            tip: str = "HEAD", start: str | None = None) -> Self:
        """Resolve the requested revisions once, before mining starts."""
        folder = Path(folder).resolve(strict=True)
        if git_output(folder, "rev-parse", "--is-shallow-repository").strip() == b"true":
            raise ValueError(f"Complete Git history required: {folder}")
        tip = resolve_revision(folder, tip)
        root = git_output(folder, "rev-list", "--first-parent", "--max-parents=0", tip).decode().strip()
        if not name:
            remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=folder,
                                    capture_output=True, text=True).stdout.strip()
            match = re.fullmatch(r"(?:git@github\.com:|https?://(?:[^/@]+@)?github\.com/|ssh://git@github\.com/)([^?#]+)", remote)
            name = match[1].removesuffix(".git") if match else f"{folder.name}@{root}"
        start = resolve_revision(folder, start) if start else root
        return cls(folder, name, tip, start)

    def commits(self) -> Iterator[tuple[str, str, str, list[str]]]:
        """Yield (commit, tree, UTC timestamp, ordered parents) from start through tip."""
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
