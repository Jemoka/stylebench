"""Join compact native shards and keep later outcomes separate from all training and prediction inputs."""

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from stylebench.analysis.exposure_history import ExposureHistory


def run(root, campaign, dest, last, whole_project=False):
    """Replay edit events in order and truncate active versions at the training boundary."""
    jobs = json.loads((root / "shards/jobs.json").read_text())
    release = defaultdict(list)
    for repo, segment, start, tip, size in jobs:
        release[segment].append((start, tip, int(size)))
    archived = (
        set()
        if whole_project
        else {
            (r["path"], hashlib.sha256(r["code"].encode()).hexdigest())
            for r in map(json.loads, (campaign / "entry.jsonl").open())
        }
    )
    dest.mkdir(exist_ok=False, parents=True)
    counts = Counter()
    num = 0
    cutoffs = {}
    streams = {
        k: gzip.open(dest / (k + ".jsonl.gz"), "wt", compresslevel=3)
        for k in ("entries", "development", "heldout", "annual-censors")
    }
    for segment, blocks in release.items():
        git = ["git", "-C", repo]
        ordered = subprocess.check_output(
            git
            + [
                "log",
                "--reverse",
                "--first-parent",
                "--format=%H %ct",
                blocks[0][0] + ".." + segment,
            ],
            text=True,
        )
        revs = [s.split()[0] for s in ordered.splitlines()]
        years = [
            datetime.fromtimestamp(int(s.split()[1]), timezone.utc).year
            for s in ordered.splitlines()
        ]
        cutoffs[segment] = {
            str(y): next((i for i, v in enumerate(years) if v > y), len(years))
            for y in range(2000, 2014)
        }
        first_year = datetime.fromtimestamp(
            int(ordered.splitlines()[0].split()[1]), timezone.utc
        ).year
        if last and first_year > last:
            continue
        reached_boundary = whole_project
        seq = 0
        active = {}
        ambiguous = Counter()
        prior = defaultdict(lambda: deque(maxlen=32))
        torn = False
        last_year = 0
        last_rev = None
        highest_year = 0
        graph = ExposureHistory()
        for start, tip, size in blocks:
            if torn:
                break
            shard = root / "compact" / segment / (tip + ".jsonl.gz")
            if not shard.exists():
                raise FileNotFoundError(shard)
            with gzip.open(shard, "rt") as f:
                for line in f:
                    event = json.loads(line)
                    assert event["commit"] == revs[seq]
                    seq += 1
                    year = int(event["date"][:4])
                    if last and year > last:
                        torn = True
                        break
                    if highest_year and year > highest_year and highest_year < 2014:
                        for prior_row in active.values():
                            if prior_row["phase"] == "development":
                                partial = dict(
                                    index=prior_row["index"],
                                    year=highest_year,
                                    stop=seq - 1,
                                    ticks=prior_row["ticks"],
                                )
                                print(
                                    json.dumps(partial, separators=(",", ":")),
                                    file=streams["annual-censors"],
                                )
                    highest_year = max(year, highest_year)
                    edited = {
                        (b["source"]["path"], b["source"]["name"])
                        for b in event["births"]
                    }
                    callers_changed = {tuple(k.split("\0")[:2]) for k in event["ticks"]}
                    graph.advance(seq, edited, callers_changed)
                    if year >= 2014 and not reached_boundary:
                        # Before entering the held-out period, freeze training exposure for all live versions.
                        for row in active.values():
                            if row["phase"] == "development":
                                end = dict(
                                    index=row["index"],
                                    stop=seq - 1,
                                    end=last_rev,
                                    end_year=min(2013, last_year),
                                    ticks=row["ticks"],
                                    observed_change=False,
                                )
                                print(
                                    json.dumps(end, separators=(",", ":")),
                                    file=streams["development"],
                                )
                        reached_boundary = True
                    for token, confirmed in event["closed"]:
                        if ambiguous[token]:
                            ambiguous[token] -= 1
                            continue
                        row = active.pop(token, None)
                        if row is None:
                            continue
                        phase = row["phase"]
                        if phase == "development" and reached_boundary:
                            phase = None
                        if phase:
                            end = dict(
                                index=row["index"],
                                stop=seq,
                                end=event["commit"],
                                end_year=year,
                                ticks=row["ticks"],
                                observed_change=confirmed,
                            )
                            print(
                                json.dumps(end, separators=(",", ":")),
                                file=streams[phase],
                            )
                        if confirmed and row["callers"] and row["ticks"] >= 3:
                            prior[row["site"]].append((row["index"], row["ticks"], seq))
                    for token in event["ticks"]:
                        if token in active:
                            active[token]["ticks"] += 1
                    for birth in event["births"]:
                        token = birth["token"]
                        src = birth["source"]
                        site = src["path"], src["name"]
                        if ambiguous[token] or token in active:
                            if token in active:
                                old = active.pop(token)
                                if old["phase"] and not (
                                    old["phase"] == "development" and reached_boundary
                                ):
                                    print(
                                        json.dumps(
                                            dict(
                                                index=old["index"],
                                                stop=seq,
                                                end=event["commit"],
                                                end_year=year,
                                                ticks=old["ticks"],
                                                observed_change=False,
                                            )
                                        ),
                                        file=streams[old["phase"]],
                                    )
                                ambiguous[token] = 1
                            ambiguous[token] += 1
                            counts["ambiguous"] += 1
                            continue
                        phase = "heldout" if reached_boundary else "development"
                        if reached_boundary and year < 2014 and not whole_project:
                            phase = None
                            counts["anomalous"] += 1
                        assert all(t <= seq for _, _, t in prior[site])
                        raw_hash = token.split("\0")[-1]
                        overlap = (
                            site[0],
                            birth.get("text_hash", raw_hash),
                        ) in archived
                        info = dict(
                            index=num,
                            segment=segment,
                            born=seq,
                            start=event["commit"],
                            year=year,
                            overlap=overlap,
                            history=list(prior[site]),
                            activity=graph.describe(
                                site,
                                [
                                    (c["path"], c["name"])
                                    for c in birth["caller_sources"]
                                ],
                            ),
                            changes_in_commit=len(edited),
                            caller_ticks_in_commit=len(callers_changed),
                            **birth,
                        )
                        print(
                            json.dumps(info, separators=(",", ":")),
                            file=streams["entries"],
                        )
                        active[token] = dict(
                            index=num,
                            site=site,
                            phase=phase,
                            callers=birth["callers"],
                            ticks=0,
                        )
                        num += 1
                        counts["entries"] += 1
                    last_year = year
                    last_rev = event["commit"]
        for row in active.values():
            phase = row["phase"]
            if not phase or (phase == "development" and reached_boundary):
                continue
            end = dict(
                index=row["index"],
                stop=seq - int(torn),
                end=None,
                end_year=last_year,
                ticks=row["ticks"],
                observed_change=False,
            )
            print(json.dumps(end, separators=(",", ":")), file=streams[phase])
    for stream in streams.values():
        stream.close()
    (dest / "year-cutoffs.json").write_text(json.dumps(cutoffs, indent=2) + "\n")
    (dest / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(dict(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("campaign", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--through", type=int)
    p.add_argument(
        "--whole-project",
        action="store_true",
        help="Keep the entire history in the separate transfer outcome stream",
    )
    args = p.parse_args()
    run(args.root, args.campaign, args.out, args.through, args.whole_project)
