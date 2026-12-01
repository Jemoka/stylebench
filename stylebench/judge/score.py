"""Paired judge-minus-constant log scores for the frozen human sample."""

import math
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import mean


def clip(p):
    return max(0.01, min(0.99, p))


def log_score(p, labels):
    return mean(math.log(p if improved else 1 - p) for improved in labels)


def accuracy(p, labels):
    if p == 0.5:
        return 0.5
    return mean((p > 0.5) == improved for improved in labels)


def score(forecasts, votes_file, sample, split):
    votes = defaultdict(list)
    raters = defaultdict(set)
    with closing(
        sqlite3.connect(votes_file.resolve().as_uri() + "?mode=ro", uri=True)
    ) as votes_db:
        for key, reviewer, response in votes_db.execute(
            """SELECT p.pair_key,j.reviewer,j.response FROM judgments j JOIN study_pairs p
               ON p.left_id=j.left_id AND p.right_id=j.right_id
               WHERE p.split IN ('dev',?)""",
            (split,),
        ):
            if response not in ("yes", "no", "skip"):
                raise ValueError(f"Unknown vote for {key}")
            votes[key].append(response)
            raters[key].add(reviewer)
    keys = [k for k in sample if k.split("|")[2] in ("dev", split)]
    for key in keys:
        if len(votes[key]) != 2 or len(raters[key]) != 2:
            raise ValueError(
                f"Expected two independent ballots for {key}, found {len(votes[key])}"
            )
    dev = Counter(v for k in keys if k.split("|")[2] == "dev" for v in votes[k])
    baseline = clip((dev["yes"] + 0.5) / (dev["yes"] + dev["no"] + 1))
    groups = defaultdict(list)
    counts = Counter()
    for key in keys:
        _, repo, period, _, _ = key.split("|")
        if period != split:
            continue
        attempts = forecasts.execute(
            "SELECT p FROM attempts WHERE pair_key=? ORDER BY attempt", (key,)
        ).fetchall()
        if not attempts or attempts[-1][0] is None and len(attempts) != 2:
            raise ValueError(f"No completed prediction for {key}")
        fallback = attempts[-1][0] is None
        p = baseline if fallback else clip(attempts[-1][0])
        counts["fallback_diffs"] += fallback
        counts.update(votes[key])
        labels = [v == "yes" for v in votes[key] if v != "skip"]
        counts["two_decisive"] += len(labels) == 2
        counts["two_decisive_agree"] += len(labels) == 2 and labels[0] == labels[1]
        group = groups[repo]
        if not labels:
            counts["all_skip_diffs"] += 1
            continue
        group.append(
            (
                log_score(p, labels),
                log_score(baseline, labels),
                accuracy(p, labels),
                accuracy(baseline, labels),
            )
        )
    empty = [r for r, rows in groups.items() if not rows]
    supported = [rows for rows in groups.values() if rows]
    result = {
        "split": split,
        "constant_p_improved": baseline,
        "votes": dict(counts),
        "scored_diffs_by_repo": {r: len(rows) for r, rows in groups.items()},
        "no_decisive_votes": empty,
    }
    if not supported:
        return dict(result, decision="inconclusive")
    names = ("judge_nats", "constant_nats", "judge_accuracy", "constant_accuracy")
    result.update(
        {
            name: mean(mean(row[i] for row in rows) for rows in supported)
            for i, name in enumerate(names)
        }
    )
    gains = [[row[0] - row[1] for row in rows] for rows in supported]
    rng = random.Random(20261201)
    bootstrap = sorted(
        mean(sum(rng.choices(g, k=len(g))) / len(g) for g in gains)
        for _ in range(10000)
    )
    lo, hi = bootstrap[249], bootstrap[9749]
    decision = "inconclusive"
    if split == "dev":
        decision = "dev only"
    elif not empty and lo > 0:
        decision = "YES"
    elif not empty and hi <= 0:
        decision = "NO"
    return dict(
        result, gain_nats=mean(map(mean, gains)), interval=[lo, hi], decision=decision
    )
