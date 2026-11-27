"""Decide training cohort size without opening a validation or test file."""

import argparse
import json
from pathlib import Path

import numpy as np

from stylebench.analysis.cohort import Cohort, FileBootstrap
from stylebench.analysis.design import design
from stylebench.analysis.hazard import Hazard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("first_year", type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    years = list(range(args.first_year, cfg["validation_year"]))
    c = Cohort(args.output / "cohorts", years, cfg)
    keep = c.informative
    files = np.unique(c.files[keep])
    report = dict(years=years, eligible=len(c.rows), informative=int(keep.sum()), events=int(c.events.sum()),
                  files=len(files), counts=c.counts, passed=False)
    if (report["informative"] >= cfg["minimum_versions"] and report["events"] >= cfg["minimum_events"]
            and len(files) >= cfg["minimum_files"]):
        paired = []
        by_seed = {}
        for seed in cfg["split_seeds"]:
            gain = np.zeros(len(c.rows))
            for fold in np.array_split(np.random.default_rng(seed).permutation(files), 5):
                test = np.isin(c.files, fold) & keep
                train = ~np.isin(c.files, fold) & keep
                for arm, penalty, sign in (("common", 0, -1), ("metadata", cfg["penalties"][0], 1)):
                    X = design(c.rows, train, arm, None)
                    fit = Hazard(cfg["bands"], penalty).fit(X[train], c.ticks[train], c.events[train])
                    gain[test] += sign * fit.score(X[test], c.ticks[test], c.events[test])
            paired.append(gain[keep])
            by_seed[seed] = float(gain[keep].mean())
        boot = FileBootstrap(c.files[keep], cfg)
        gains = np.mean(paired, axis=0)
        se = float(boot.means(gains).std(ddof=1))
        report.update(seed_gains=by_seed, crossfit_gain=boot.interval(gains), se=se, detectable_gain=2.8*se,
                      passed=2.8*se <= cfg["target_gain"])
    target = args.output / f"sizing-{years[0]}.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("years", "eligible", "informative", "events", "files", "passed")}))
