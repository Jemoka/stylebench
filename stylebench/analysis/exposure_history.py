"""Summarize target, caller and file activity as of an observed repository commit."""
from bisect import bisect_left
from collections import defaultdict

import numpy as np


class ExposureHistory:
    windows = (16, 64, 256, 1024)

    def __init__(self):
        self.edits = defaultdict(list)
        self.caller_changes = defaultdict(list)
        self.file_edits = defaultdict(list)
        self.sequence = -1

    def advance(self, sequence, edited, caller_changed):
        """Ingest one commit before describing any version born on that commit."""
        if sequence <= self.sequence:
            raise ValueError("Repository commits must be processed in increasing order")
        self.sequence = sequence
        edited = set(edited)
        for site in edited:
            self.edits[site].append(sequence)
        for site in set(caller_changed):
            self.caller_changes[site].append(sequence)
        for path in {path for path, _ in edited}:
            self.file_edits[path].append(sequence)

    def describe(self, site, callers):
        """Return the recent history of a target and the callers visible at this entry."""
        at = self.sequence
        edits = self.edits[site]
        changes = self.caller_changes[site]
        files = self.file_edits[site[0]]
        caller_edits = [self.edits[c] for c in set(callers)]
        ages = [at - times[-1] for times in caller_edits if times]
        values = [len(edits), len(changes), len(files), len(caller_edits), len(ages),
                  float(np.min(ages)) if ages else 0., float(np.median(ages)) if ages else 0.]
        for times in (edits, changes, files):
            values.extend(at - times[-k] if len(times) >= k else 0 for k in (1, 2, 4, 8))
        for window in self.windows:
            left = at - window + 1
            recent_edits, recent_calls, recent_file = (len(v) - bisect_left(v, left) for v in (edits, changes, files))
            active = [len(v) - bisect_left(v, left) for v in caller_edits]
            values.extend((recent_edits, recent_calls, recent_file, sum(active),
                           sum(n > 0 for n in active), (recent_calls + 1) / (recent_edits + 1)))
        return values
