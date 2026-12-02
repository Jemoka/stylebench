"""Replay a year-end prefix and align its eligible versions with the full trajectory's entry IDs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from episodes import run


def records(path):
    """Stream one gzip-compressed replay ledger in chronological order."""
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("year", type=int)
    parser.add_argument(
        "output",
        type=Path,
        help="New directory for the truncated replay and training.npz",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new output directory")
    full = {
        (row["segment"], row["born"], row["token"]): row["index"]
        for row in records(args.replay / "corpus/entries.jsonl.gz")
    }
    run(args.replay, args.replay, args.output, args.year, whole_project=True)
    positions = []
    callers = []
    for row in records(args.output / "entries.jsonl.gz"):
        positions.append(full[row["segment"], row["born"], row["token"]])
        callers.append(row["callers"])
    labels = []
    for outcome in records(args.output / "heldout.jsonl.gz"):
        i = outcome["index"]
        if outcome["end_year"] > args.year:
            raise ValueError("Outcome crosses the training cutoff")
        if callers[i] > 0 and outcome["ticks"] >= 3:
            labels.append((positions[i], outcome["ticks"], outcome["observed_change"]))
    if not labels:
        parser.error("No eligible training versions by the requested year")
    ids, ticks, revised = zip(*sorted(labels), strict=True)
    np.savez_compressed(
        args.output / "training.npz", ids=ids, ticks=ticks, event=revised
    )
    print(f"{len(labels)} training versions, {sum(revised)} observed revisions.")
