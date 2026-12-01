"""Track which observed function edits introduced the lines present in later versions."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from math import log1p
from statistics import median


@dataclass
class LineSnapshot:
    source_hash: bytes
    commit: int
    revision: int
    origins: list[tuple[int, int] | None]


def age_summary(origins, commit, revision):
    """Describe observed origins and report how many lines have left-censored histories."""
    known = [v for v in origins if v is not None]
    weights = Counter(known)
    fractions = [n / len(known) for n in weights.values()]
    ages = [commit - c for c, _ in known]
    revisions = [revision - r for _, r in known]
    return [len(known) / max(1, len(origins)), log1p(median(ages)) if ages else 0.,
            log1p(max(ages, default=0)), log1p(median(revisions)) if revisions else 0.,
            log1p(max(revisions, default=0)), sum(r == 1 for r in revisions)/max(1,len(revisions)),
            sum(f*f for f in fractions)]


class LineHistory:
    def __init__(self):
        self.snapshots = {}

    def advance(self, site, commit, before, after):
        """Align exact lines. Unknown origins stay unknown until a later edit replaces the line."""
        previous = self.snapshots.get(site)
        if previous is not None and previous.commit >= commit:
            raise ValueError("Each function needs a single unambiguous version per commit")
        matched = previous is not None and before is not None and sha256(before).digest() == previous.source_hash
        old = before.splitlines() if before is not None else []
        new = after.splitlines()
        revision = previous.revision + 1 if matched else 0
        origins = previous.origins if matched else [None] * len(old)
        # A missing parent body cannot distinguish a genuine introduction from the start of tracking.
        incoming = (commit, revision) if before is not None else None
        carried, removed, retained, changed = [], [], [], []
        for tag, i, j, a, b in SequenceMatcher(None, old, new).get_opcodes():
            if tag == "equal":
                retained.extend(origins[i:j])
                carried.extend(origins[i:j])
            else:
                removed.extend(origins[i:j])
                carried.extend([incoming] * (b-a))
                changed.append((i, j))
        self.snapshots[site] = LineSnapshot(sha256(after).digest(), commit, revision, carried)
        recent = [i for i, origin in enumerate(origins) if origin is not None and origin[1] == revision-1]
        gaps = []
        for start, stop in changed:
            at = bisect_left(recent, start)
            if recent:
                distances = [max(0, start - j, j - max(start, stop-1)) for j in recent[max(0,at-1):at+1]]
                gaps.append(min(distances))
        added = len(new) - len(retained)
        summary = [float(matched), float(before is not None), log1p(revision), log1p(len(changed)),
                   added/max(1,len(new)), len(removed)/max(1,len(old)), float(bool(gaps)),
                   min(gaps, default=0)/max(1,len(old)), sum(g<=1 for g in gaps)/max(1,len(gaps))]
        return summary + age_summary(removed,commit,revision) + age_summary(retained,commit,revision)
