"""Describe other functions revised in the patch that introduces a version."""
from collections import defaultdict
from itertools import groupby

import numpy as np


class PeerLifetimes:
    """The first four columns encode patch scope. The final six describe observed durations."""

    @staticmethod
    def summarize(totals):
        sites, observed_sites, observations, log_sum, minimum, long_lived = totals
        divisor = max(1, observations)
        return (np.log1p(sites), np.log1p(observed_sites)), (
            log_sum / divisor, minimum / divisor, long_lived / divisor
        )

    def __call__(self, entries):
        output = np.empty((len(entries), 10), dtype=float)
        for (_, commit), batch in groupby(entries, key=lambda row: (row["segment"], row["born"])):
            rows = list(batch)
            completed = defaultdict(dict)
            for row in rows:
                observed = completed[row["path"], row["name"]]
                for previous, count, end in row["history"]:
                    if end == commit:
                        if previous >= row["index"] or count < 3:
                            raise ValueError("Invalid completed predecessor")
                        if observed.setdefault(previous, count) != count:
                            raise ValueError("Two lifetimes for the same previous version")

            sites = {}
            files = defaultdict(lambda: np.zeros(6))
            patch = np.zeros(6)
            for site, observed in completed.items():
                counts = np.fromiter(observed.values(), dtype=int)
                stats = np.array([1, bool(observed), len(counts), np.log(counts).sum(),
                                  (counts == 3).sum(), (counts >= 10).sum()])
                sites[site] = stats
                files[site[0]] += stats
                patch += stats
            for row in rows:
                file = files[row["path"]]
                nearby = self.summarize(file - sites[row["path"], row["name"]])
                elsewhere = self.summarize(patch - file)
                output[row["index"]] = (*nearby[0], *elsewhere[0], *nearby[1], *elsewhere[1])
        return output
