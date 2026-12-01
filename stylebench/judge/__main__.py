"""Verify frozen inputs, forecast binary votes, or score a completed human sample."""

import argparse
import fcntl
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

from .forecast import digest, forecast, request_body
from .packets import render
from .score import score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("verify", "forecast", "score"))
parser.add_argument(
    "--config",
    type=Path,
    required=True,
    help="Directory containing judge.json and the frozen manifests",
)
parser.add_argument(
    "--source", type=Path, help="Directory with blobs/*.gz or owner--repo.git checkouts"
)
parser.add_argument("--split", choices=("dev", "test"), required=True)
parser.add_argument("--scope", choices=("population", "sample"), default="population")
parser.add_argument("--forecasts", type=Path, help="Durable prediction SQLite database")
parser.add_argument(
    "--votes", type=Path, help="Coordinator's SQLite export, needed only for scoring"
)
args = parser.parse_args()
config = json.loads((args.config / "judge.json").read_bytes())
files = {}
for name, field in (
    ("population.jsonl", "population"),
    ("human-sample.json", "sample"),
):
    raw = (args.config / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config[field + "_sha256"]:
        parser.error("Frozen manifest changed: " + name)
    files[field] = raw
population = [json.loads(line) for line in files["population"].splitlines()]
sample = set(json.loads(files["sample"])["pair_keys"])
keys = {row["key"] for row in population}
if len(keys) != len(population) or not sample <= keys:
    parser.error("Invalid population or sample keys")
if args.stage != "verify" and not args.forecasts:
    parser.error("--forecasts is required")
if args.stage == "score":
    if not args.votes:
        parser.error("--votes is required")
    with closing(
        sqlite3.connect(args.forecasts.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if db.execute("SELECT signature FROM recipe").fetchone() != (digest(config),):
            parser.error("This database belongs to a different judge configuration")
        print(json.dumps(score(db, args.votes, sorted(sample), args.split), indent=2))
else:
    if not args.source:
        parser.error("--source is required")
    with ExitStack() as stack:
        if args.stage == "forecast":
            args.forecasts.parent.mkdir(exist_ok=True, parents=True)
            lock = stack.enter_context(Path(str(args.forecasts) + ".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db = stack.enter_context(closing(sqlite3.connect(args.forecasts)))
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS recipe(signature TEXT PRIMARY KEY)"
                )
                db.execute(
                    "INSERT INTO recipe SELECT ? WHERE NOT EXISTS (SELECT 1 FROM recipe)",
                    (digest(config),),
                )
                if db.execute("SELECT signature FROM recipe").fetchone() != (
                    digest(config),
                ):
                    parser.error("Use a separate database for each judge configuration")
                db.execute("""CREATE TABLE IF NOT EXISTS attempts(pair_key TEXT,attempt INTEGER,request_hash TEXT,
                    model TEXT,response_id TEXT,usage TEXT,p REAL,error TEXT,raw_reply TEXT,
                    PRIMARY KEY(pair_key,attempt))""")
                db.execute("""CREATE VIEW IF NOT EXISTS predictions AS
                    SELECT pair_key, request_hash, model, p AS p_improved,
                    CASE WHEN p > 0.5 THEN 'Improved' WHEN p < 0.5 THEN 'Worsened'
                         WHEN p = 0.5 THEN 'Tie' END AS predicted_choice,
                    CASE WHEN p IS NULL THEN 'constant fallback' ELSE 'model' END AS source
                    FROM attempts WHERE p IS NOT NULL OR attempt=2""")
        counts = Counter()
        max_bytes = 0
        for row in population:
            key = row["key"]
            if row["split"] != args.split or (
                args.scope == "sample" and key not in sample
            ):
                continue
            body = request_body(config, render(row, args.source, config["question"]))
            max_bytes = max(max_bytes, len(body["input"].encode()))
            if args.stage == "forecast":
                forecast(db, key, body)
            counts[row["sides"][1]["repository"]] += 1
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "split": args.split,
                    "diffs": sum(counts.values()),
                    "by_repository": counts,
                    "largest_input_bytes": max_bytes,
                },
                indent=2,
            )
        )
