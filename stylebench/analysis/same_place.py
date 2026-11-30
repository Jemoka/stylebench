"""Audit same-place pairs or compare raw survival and direct BT on their winners."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stylebench.analysis.cohort import FileBootstrap
from stylebench.analysis.design import NUMERIC, design
from stylebench.analysis.oracle import OracleCohort
from stylebench.analysis.pair_utility import fit_utilities
from stylebench.analysis.same_place_pairs import SamePlacePairs


class PairStudy:
    def __init__(self, rows, config):
        self.config = config
        self.splits = {split: SamePlacePairs([r for r in rows if (r["year"] < config["first_test_year"]) == earlier])
                       for split, earlier in (("training", True), ("test", False))}

    def evaluate(self):
        train, test = self.splits["training"], self.splits["test"]
        if not len(train.winner) or test.counts["paired_files"] < 2:
            return dict(decision="inconclusive", reason="Need training winners and at least two test files with winners")
        rows = train.rows + test.rows
        ticks = np.array([r["ticks"] - self.config["landmark"] for r in train.rows])
        n = len(train.rows)
        X = design(rows, np.arange(n), "metadata", None)
        models = fit_utilities(X[:n], train, ticks, self.config)
        features = [*NUMERIC, *sorted({row["subsystem"] for row in train.rows})]
        results = dict(models=models, feature_columns=features, groups={})
        for split, sample in self.splits.items():
            block = X[:n] if split == "training" else X[n:]
            differences = block[sample.winner] - block[sample.loser]
            boot = FileBootstrap(sample.files, self.config)
            group = dict(arms={}, paired_differences={})
            scores = {}
            for arm, model in models.items():
                margin = differences @ model["utility_weights"]
                scores[arm] = -np.logaddexp(0, -margin)
                group["arms"][arm] = dict(log_scores=scores[arm].tolist(), score=boot.interval(scores[arm]))
            for a, b in (("bt", "pooled_raw"), ("bt", "region_raw"), ("region_raw", "pooled_raw")):
                group["paired_differences"][f"{a}_minus_{b}"] = boot.interval(scores[a] - scores[b])
            results["groups"][split] = group
        _, lower, upper = results["groups"]["test"]["paired_differences"]["bt_minus_pooled_raw"]
        results["decision"] = "validated" if lower > 0 else "invalidated" if upper < 0 else "inconclusive"
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "evaluate"))
    parser.add_argument("config", type=Path)
    parser.add_argument("repo", type=Path, help="FFmpeg Git checkout")
    parser.add_argument("output", type=Path, help="Artifact directory")
    args = parser.parse_args()
    cohort = OracleCohort(args.config, args.repo)
    study = PairStudy(cohort.rows, cohort.config)
    report = dict(config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  annual=cohort.counts, splits={k: s.manifest() for k, s in study.splits.items()})
    if args.stage == "evaluate":
        report.update(study.evaluate())
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as staging:
        artifact = Path(staging) / f"{args.stage}.json"
        artifact.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        artifact.replace(args.output / artifact.name)
    print(json.dumps({s: dict(p.counts) for s, p in study.splits.items()}))
    if "decision" in report:
        print(report["decision"])
