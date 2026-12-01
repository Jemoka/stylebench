"""Describe maintenance of a function and its callers using only earlier repository commits."""
from collections import Counter, defaultdict, deque
from math import log1p


class OwnershipHistory:
    def __init__(self, window=32):
        if window < 1:
            raise ValueError("The edit-history window must be positive")
        self.sites = defaultdict(lambda: deque(maxlen=window))
        self.files = defaultdict(lambda: deque(maxlen=window))
        self.sequence = -1

    def describe(self, sequence, site, callers, author):
        if sequence <= self.sequence:
            raise ValueError("Describe the incoming commit before recording its edits")
        target = dict(self.sites.get(site, ()))
        file = dict(self.files.get(site[0], ()))
        caller = {t: a for c in set(callers) for t, a in self.sites.get(c, ())}
        distributions = []
        result = []
        for edits in (target, caller, file):
            names = Counter(a for a in edits.values() if a)
            total = sum(names.values())
            distribution = {a: n / total for a, n in names.items()}
            last = max((t for t, a in edits.items() if a and a == author), default=None)
            result.extend((log1p(len(edits)), log1p(len(names)), sum(p*p for p in distribution.values()),
                           distribution.get(author, 0.), log1p(sequence-last) if last is not None else 0.))
            distributions.append(distribution)
        own, caller_owners, surrounding = distributions
        for group in (caller_owners, surrounding):
            result.append(sum(min(p, group.get(a, 0.)) for a, p in own.items()))
        both = len(target.keys() & caller.keys())
        result.extend((both / max(1, len(target)), both / max(1, len(caller))))
        return result

    def advance(self, sequence, sites, author):
        if sequence <= self.sequence:
            raise ValueError("Commit order must increase within a trajectory")
        self.sequence = sequence
        sites = set(sites)
        for site in sites:
            self.sites[site].append((sequence, author))
        for path in {p for p, _ in sites}:
            self.files[path].append((sequence, author))
