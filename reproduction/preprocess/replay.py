"""Rebuild the paper's source packets for one pinned Git trajectory."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from compact import compact
from episodes import run
from mine import mine

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    trajectories = json.loads(Path(__file__).with_name("trajectories.json").read_text())
    parser.add_argument("trajectory", choices=sorted(trajectories))
    parser.add_argument(
        "checkout",
        type=Path,
        help="Clone or mirror containing the specified Git objects",
    )
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    repo = args.checkout.resolve()
    root = args.output.resolve()
    if root.exists():
        parser.error(f"Output exists: {root}. Choose a new directory.")
    jobs = [
        [str(repo), segment, base, tip, int(size)]
        for segment, base, tip, size in trajectories[args.trajectory]
    ]
    for rev in {v for _, segment, base, tip, _ in jobs for v in (segment, base, tip)}:
        result = subprocess.run(
            ["git", "-C", repo, "cat-file", "-e", rev + "^{commit}"],
            capture_output=True,
        )
        if result.returncode:
            parser.error(
                f"Missing commit {rev} in {repo}. Fetch the full history and its archived refs."
            )
    shards = root / "shards"
    shards.mkdir(parents=True)
    (shards / "jobs.json").write_text(json.dumps(jobs) + "\n")
    for repo_path, segment, base, tip, size in jobs:
        raw = mine((repo_path, segment, base, tip, size, shards))
        compact((repo_path, segment, base, tip, size, raw, root / "compact"))
    run(root, root, root / "corpus", None, whole_project=True)
    # Collect Git metadata for all trajectories, including forks not reachable from the default branch.
    tips = list(dict.fromkeys(j[1] for j in jobs))
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("native_inputs.py"),
            root / "corpus",
            repo,
            root / "inputs",
            *tips,
        ],
        check=True,
    )
