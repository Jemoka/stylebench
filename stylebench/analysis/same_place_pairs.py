"""Strict winner labels on an integer survival clock, within one chronological split."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np


class SamePlacePairs:
    def __init__(self, rows):
        self.rows = [r for r in rows if r["observed_change"]]
        self.regions = [(r["path"], r["name"]) for r in self.rows]
        versions = defaultdict(list)
        for i, region in enumerate(self.regions):
            versions[region].append(i)
        self.counts = Counter(named_versions=len(rows), censored_excluded=len(rows) - len(self.rows),
                              versions=len(self.rows), regions=len(versions), exact_ties=0)
        winners = []
        for members in versions.values():
            for i, j in combinations(members, 2):
                left, right = self.rows[i]["ticks"], self.rows[j]["ticks"]
                if left == right:
                    self.counts["exact_ties"] += 1
                else:
                    winners.append((i, j) if left > right else (j, i))
        self.winner, self.loser = np.array(winners, dtype=int).reshape(-1, 2).T
        self.files = np.array([self.rows[w]["path"] for w in self.winner], dtype=str)
        self.counts.update(strict_pairs=len(winners), paired_files=len(set(self.files)),
                           paired_regions=len({self.regions[w] for w in self.winner}))

    def manifest(self):
        versions = [{field: row[field] for field in ("year", "path", "name", "start", "byte", "ticks",
                                                     "observed_change", "end", "cutoff")} for row in self.rows]
        return dict(counts=dict(self.counts), versions=versions,
                    winner_loser=np.column_stack((self.winner, self.loser)).tolist())
