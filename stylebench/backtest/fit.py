"""Validate one survival arm on 2021, refit through 2021 and score 2022."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stylebench.backtest.design import design, embeddings
from stylebench.backtest.hazard import Hazard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("cohorts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("common", "metadata", "embedding"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = []
    for year, (_, cutoff) in config["windows"].items():
        with (args.cohorts / f"{year}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["year"] != int(year) or row["cutoff"] != cutoff:
                    raise ValueError("Annual cohort provenance mismatch")
                if row["ticks"] >= config["landmark"] and row["callers"] >= config["min_callers"]:
                    rows.append(row)
    years = np.array([row["year"] for row in rows])
    ticks = np.array([row["ticks"] - config["landmark"] for row in rows])
    ended = np.array([row["end"] is not None for row in rows], dtype=bool)
    for year in (2020, 2021, 2022):
        if not ended[years == year].any():
            raise ValueError(f"Inconclusive: no eligible observed endpoints in {year}")
    vectors = embeddings(rows, config) if args.arm == "embedding" else None
    train = years == 2020
    valid = years == 2021
    features = design(rows, train, args.arm, vectors)
    scores = {}
    for penalty in ([0] if args.arm == "common" else config["penalties"]):
        model = Hazard(config["bands"], penalty).fit(features[train], ticks[train], ended[train])
        scores[penalty] = float(model.score(features[valid], ticks[valid], ended[valid]).mean())
    best = max(scores, key=lambda p: (scores[p], p))
    train = years < 2022
    test = years == 2022
    features = design(rows, train, args.arm, vectors)
    model = Hazard(config["bands"], best).fit(features[train], ticks[train], ended[train])
    log_scores = model.score(features[test], ticks[test], ended[test])
    probabilities = model.survival(features[test], config["horizons"])
    predictions = []
    for row, score, survival in zip((row for row in rows if row["year"] == 2022), log_scores, probabilities, strict=True):
        pred = {key: row[key] for key in ("path", "start", "byte", "end", "ticks")}
        predictions.append(dict(**pred, log_score=float(score), survival=survival.tolist()))
    result = dict(arm=args.arm, penalty=best, validation=scores, horizons=config["horizons"],
                  windows=config["windows"], test=predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        target = Path(temporary) / f"{args.arm}.json"
        target.write_text(json.dumps(result, allow_nan=False))
        target.replace(args.output / target.name)
