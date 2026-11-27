"""Measure file edits preceding a pinned hunk."""

import subprocess
from datetime import datetime, timedelta, timezone

from stylebench.analysis.featurize.base import FeaturizationEngine
from stylebench.ast import Hunk


class FileChurn(FeaturizationEngine[int]):
    """Count first-parent commits to a path in the days before the hunk's pin."""

    NAME = "churn"

    def __init__(self, days: int = 90) -> None:
        super().__init__()
        self._window = timedelta(days=days)

    def __call__(self, hunk: Hunk) -> int:
        repo, revision = hunk.repo, hunk.revision
        snapshot = subprocess.check_output(
            ["git", "show", "-s", "--format=%ct %P", revision], cwd=repo, text=True,
        )
        committed_at, *parents = snapshot.split()
        if not parents:
            return 0
        timestamp = int(committed_at)
        since = datetime.fromtimestamp(timestamp, timezone.utc) - self._window
        commits = subprocess.check_output(
            ["git", "log", "--first-parent", "--format=%H", f"--since={since.isoformat()}",
             f"--until=@{timestamp}", parents[0], "--", hunk.path], cwd=repo,
        )
        return len(commits.splitlines())
