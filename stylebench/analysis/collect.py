"""Collect one annual first-parent cohort and preserve all landmark exclusions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from stylebench.analysis.featurize import Featurizer
from stylebench.analysis.featurize.featurizers import CFunctionSource, DirectCallerCount, FileChurn, SourceFeatures
from stylebench.lsp.c import CUsageProvider
from stylebench.survival import survival
from stylebench.analysis.revision import RevisionVerifier


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("year", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    verifier = RevisionVerifier() if config.get("verify_changes") else None
    start, stop = config["windows"][str(args.year)]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary, CUsageProvider(args.repo) as provider:
        featurize = Featurizer(DirectCallerCount(provider), FileChurn(), CFunctionSource())
        stage = Path(temporary) / f"{args.year}.jsonl"
        with stage.open("w") as stream:
            for record in survival(None, start, stop, args.repo, granularity="function", tqdm=True):
                hunk = record.hunk
                row = dict(year=args.year, path=hunk.path, start=record.start, end=record.end,
                           byte=hunk.start_byte, ticks=record.number, cutoff=stop)
                if record.number >= config["landmark"]:
                    if verifier is not None:
                        row["observed_change"] = record.end is not None and verifier(hunk, record.end)
                    features = featurize(hunk)
                    row.update(cast(SourceFeatures, features.pop(CFunctionSource.NAME)))
                    row.update(features)
                print(json.dumps(row), file=stream)
        stage.replace(args.output / stage.name)
