"""Recover the exact third caller change and endpoint timestamp on each archived FFmpeg history."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np


def records(path):
    """Stream commit or version records from a replay shard."""
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument(
        "training",
        type=Path,
        help="Full-index training.npz from the 2013 year-end prefix",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay = args.replay
    entries = list(records(replay / "inputs/index.jsonl.gz"))
    births = {(r["segment"], r["born"], r["token"]): r["index"] for r in entries}
    assert len(births) == len(entries)
    blocks = defaultdict(list)
    for _, segment, _, tip, _ in json.loads((replay / "shards/jobs.json").read_text()):
        blocks[segment].append(tip)
    ticks = defaultdict(list)
    times = {}
    for segment, tips in blocks.items():
        active = {}
        clock = [0]
        for tip in tips:
            for event in records(replay / "compact" / segment / (tip + ".jsonl.gz")):
                seq = len(clock)
                clock.append(int(datetime.fromisoformat(event["date"]).timestamp()))
                for token, _ in event["closed"]:
                    active.pop(token, None)
                for token in event["ticks"]:
                    if token in active:
                        ticks[active[token]].append(seq)
                for birth in event["births"]:
                    token = birth["token"]
                    idx = births.get((segment, seq, token))
                    if idx is None:
                        active.pop(token, None)
                    else:
                        active[token] = idx
        times[segment] = np.array(clock)
    outcomes = {
        r["index"]: r
        for stream in ("development", "heldout")
        for r in records(replay / f"corpus/{stream}.jsonl.gz")
    }
    limits = json.loads((replay / "corpus/year-cutoffs.json").read_text())
    with np.load(args.training) as train:
        fit = dict(zip(train["ids"], zip(train["ticks"], train["event"])))
    # Earlier versions can end after the training cutoff. Censor them exactly at that cutoff.
    stop = {}
    backward = 0
    for i, r in outcomes.items():
        end = r["stop"]
        if i in fit:
            cut = limits[entries[i]["segment"]]["2013"]
            end = min(end, cut)
            count, revised = fit[i]
            assert revised == (r["observed_change"] and r["stop"] <= cut)
        elif (
            2014 <= entries[i]["year"] <= 2022
            and entries[i]["callers"] > 0
            and r["ticks"] >= 3
        ):
            count, revised = r["ticks"], r["observed_change"]
        else:
            continue
        assert count == bisect_right(ticks[i], end) and count >= 3, (i, count, end)
        clock = times[entries[i]["segment"]]
        seconds = int(clock[end] - clock[ticks[i][2]])
        backward += seconds < 0
        stop[i] = (max(0, seconds) // 86400, revised)
    assert fit.keys() <= stop.keys()
    ids = np.array(sorted(stop))
    offsets = [0]
    days = []
    for row in entries:
        clock = times[row["segment"]]
        for i, count, end in row["history"]:
            assert (
                end <= row["born"]
                and i < row["index"]
                and bisect_right(ticks[i], end) == count
            )
            days.append(max(0, int(clock[end] - clock[ticks[i][2]])) // 86400)
        offsets.append(len(days))
    np.savez_compressed(
        args.output,
        ids=ids,
        days=[stop[i][0] for i in ids],
        revised=[stop[i][1] for i in ids],
        train=np.isin(ids, list(fit)),
        offsets=offsets,
        previous_days=days,
    )
    print(
        "versions",
        len(ids),
        "negative elapsed times clamped to zero",
        backward,
        flush=True,
    )
