"""Score frozen models once on contiguous later cohorts, including observed lower bounds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from stylebench.analysis.cohort import Cohort, FileBootstrap
from stylebench.analysis.design import design, embeddings
from stylebench.analysis.hazard import Hazard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    frozen = json.loads((args.output / "frozen.json").read_text())
    if frozen["config_sha256"] != hashlib.sha256(args.config.read_bytes()).hexdigest():
        raise ValueError("Study config differs from the training freeze")
    for year, digest in frozen["cohorts"].items():
        path = args.output / "cohorts" / f"{year}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training cohort {year} changed")
    valid_year, test_year = cfg["validation_year"], cfg["test_year"]
    c = Cohort(args.output / "cohorts", [*frozen["years"], valid_year, test_year], cfg)
    training = c.years < valid_year
    valid = c.years == valid_year
    test = c.years == test_year
    later_rows = [r for r, used in zip(c.rows, training) if not used]
    vectors = np.vstack((np.load(args.output / "training-embeddings.npy"), embeddings(later_rows, cfg)))
    results = args.output / "results"
    results.mkdir(exist_ok=True)
    np.save(results / "heldout-embeddings.npy", vectors[~training])
    summary = dict(cohorts=c.counts, groups={})
    raw_scores = {}
    entered_callers = np.array([r["callers"] for r in c.rows])
    for arm, params in frozen["models"].items():
        model = Hazard(cfg["bands"], params["penalty"])
        model.weights = np.array(params["weights"])
        model.intercepts = np.array(params["intercepts"])
        X = design(c.rows, training & c.informative, arm, vectors)
        scores = model.score(X, c.ticks, c.events)
        predictions = model.survival(X, cfg["horizons"])
        raw_scores[arm] = scores
        records = []
        for row, score, pred in zip(c.rows, scores, predictions, strict=True):
            out = {k: row[k] for k in ("year","start","path","byte","ticks","callers","end","observed_change")}
            records.append(dict(**out, log_score=float(score), survival=pred.tolist()))
        payload = dict(arm=arm, horizons=cfg["horizons"], training=[r for r in records if r["year"] < valid_year],
                       validation=[r for r in records if r["year"] == valid_year],
                       test=[r for r in records if r["year"] == test_year])
        (results / f"{arm}.json").write_text(json.dumps(payload, allow_nan=False))
    for name, mask in (("training", training & c.informative), ("validation", valid), ("test", test),
                       ("informative_test", test & c.informative), ("five_callers_test", test & (entered_callers >= 5)),
                       ("confirmed_test", test & c.events), ("censored_test", test & ~c.events)):
        group = dict(n=int(mask.sum()), changes=int(c.events[mask].sum()), files=len(np.unique(c.files[mask])),
                     zero_information=int((~c.informative & mask).sum()), arms={})
        if mask.any():
            boot = FileBootstrap(c.files[mask], cfg)
            for arm, scores in raw_scores.items():
                group["arms"][arm] = dict(score=boot.interval(scores[mask]),
                                          gain=boot.interval((scores-raw_scores["common"])[mask]))
        summary["groups"][name] = group
    test_result = summary["groups"]["test"]
    verdict = "inconclusive"
    if 0 < test_result["changes"] and test_result["files"] > 1:
        _, lower, upper = test_result["arms"]["metadata"]["gain"]
        if lower > 0:
            verdict = "validated"
        elif upper < 0:
            verdict = "invalidated"
    summary["verdict"] = verdict
    (results / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
