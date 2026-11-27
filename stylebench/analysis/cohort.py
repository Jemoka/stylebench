"""Eligible versions, observed caller changes and file-cluster uncertainty."""

import json
from pathlib import Path

import numpy as np


class Cohort:
    def __init__(self, directory: Path, years, config):
        self.rows = []
        self.counts = {}
        for year in years:
            entered = landmark = eligible = 0
            with (directory / f"{year}.jsonl").open() as stream:
                for row in map(json.loads, stream):
                    if row["year"] != year or row["cutoff"] != config["windows"][str(year)][1]:
                        raise ValueError(f"Cohort revision mismatch in {year}")
                    entered += 1
                    if row["ticks"] < config["landmark"]:
                        continue
                    landmark += 1
                    if row["callers"] >= config["min_callers"]:
                        eligible += 1
                        self.rows.append(row)
            self.counts[year] = dict(entered=entered, landmark=landmark, eligible=eligible)
        self.files = np.array([r["path"] for r in self.rows])
        self.ticks = np.array([r["ticks"] - config["landmark"] for r in self.rows], dtype=int)
        self.events = np.array([r["observed_change"] for r in self.rows], dtype=bool)
        self.informative = self.events | (self.ticks > 0)
        self.years = np.array([r["year"] for r in self.rows])


class FileBootstrap:
    def __init__(self, paths, config):
        self.files, self.clusters = np.unique(paths, return_inverse=True)
        rng = np.random.default_rng(config["seed"])
        self.draws = rng.integers(len(self.files), size=(config["bootstrap"], len(self.files)))
        self.counts = np.bincount(self.clusters)[self.draws].sum(axis=1)

    def means(self, values):
        sums = np.bincount(self.clusters, weights=values)
        return sums[self.draws].sum(axis=1) / self.counts

    def interval(self, values):
        return [float(np.mean(values)), *np.quantile(self.means(values), [.025, .975]).tolist()]
