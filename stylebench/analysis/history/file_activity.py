"""Entry-commit and historical file activity, computed in first-parent order."""
from bisect import bisect_left
from collections import defaultdict

import numpy as np


def commits(lines):
    current = None
    changes = []
    for line in lines:
        if line.startswith("@@"):
            if current is not None:
                yield current, changes
            current = line[2:].rstrip("\n").split("\t", 3)
            changes = []
        elif line.strip():
            changes.append(line.rstrip("\n").split("\t", 2))
    if current is not None:
        yield current, changes


class FileActivity:
    def __init__(self):
        self.edits = defaultdict(list)
        self.author_edits = defaultdict(list)
        self.authors = defaultdict(set)
        self.authored = defaultdict(int)
        self.timestamps = []
        self.previous = []
        self.previous_author = None

    def at_entry(self, order, timestamp, path, author, message, delta):
        history = self.edits[path]
        by_author = self.author_edits[path, author]
        additions, removals = delta.get(path, (0, 0))
        file_age = order-history[0] if history else 0
        elapsed = [(max(timestamp-self.timestamps[history[-k]],0)/86400,order-history[-k])
                   if len(history)>=k else (0,0) for k in (1,2,4,10)]
        counts = [len(history)-bisect_left(history, order-size) for size in (5,20,100,500,2000)]
        message_flags = ("fix", "add", "remov", "refactor", "support", "revert", "merge", "simplif",
                         "clean", "optimi", "implement", "initial", "use ", "rename", "split")
        return [additions, removals, len(delta), sum(v[0] for v in delta.values()),
                sum(v[1] for v in delta.values()), len(history), len(by_author), len(self.authors[path]),
                self.authored[author], file_age, int(path in self.previous), int(author==self.previous_author),
                len(message), len(message.split()), *counts, *(v for pair in elapsed for v in pair),
                *(int(flag in message.lower()) for flag in message_flags)]

    def observe(self, order, timestamp, author, delta):
        self.timestamps.append(timestamp)
        self.authored[author] += 1
        for path in delta:
            self.edits[path].append(order)
            self.authors[path].add(author)
            self.author_edits[path, author].append(order)
        self.previous = delta
        self.previous_author = author


def activity_matrix(entries, numstat):
    selected = defaultdict(list)
    for i, row in enumerate(entries):
        selected[row["start"]].append((i, row))
    result = [None] * len(entries)
    history = FileActivity()
    for order, ((revision, seconds, author, message), changed) in enumerate(commits(numstat)):
        timestamp = int(seconds)
        delta = {path: (int(a) if a.isdigit() else 0,int(b) if b.isdigit() else 0)
                 for a,b,path in changed}
        for i,row in selected.get(revision, ()):
            result[i] = history.at_entry(order,timestamp,row["path"],author,message,delta)
        history.observe(order,timestamp,author,delta)
    if any(row is None for row in result):
        raise ValueError("Missing entry commit on first-parent history")
    return np.log1p(result)
