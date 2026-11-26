"""Collect one annual first-parent cohort and preserve all landmark exclusions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from stylebench.backtest.features import entry_features
from stylebench.lsp.c import CUsageProvider
from stylebench.survival import survival


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("year", type=int, choices=(2020, 2021, 2022))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    start, stop = config["windows"][str(args.year)]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary, CUsageProvider(args.repo) as provider:
        stage = Path(temporary) / f"{args.year}.jsonl"
        with stage.open("w") as stream:
            for record in survival(None, start, stop, args.repo, c_functions=True, tqdm=True):
                hunk = record.hunk
                row = dict(year=args.year, path=hunk.path, start=record.start, end=record.end,
                           byte=hunk.start_byte, ticks=record.number, cutoff=stop)
                if record.number >= config["landmark"]:
                    row.update(entry_features(hunk, provider))
                print(json.dumps(row), file=stream)
        stage.replace(args.output / stage.name)
