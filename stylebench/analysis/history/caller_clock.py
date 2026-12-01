"""Replay written C calls and changes to estimate a version's past exposure at entry."""
from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
import json
import sqlite3
import zlib

import numpy as np


@dataclass
class SiteHistory:
    edits: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    lifetimes: deque = field(default_factory=lambda: deque(maxlen=12))


@dataclass
class Version:
    source: list
    born: int
    ticks: int = 0
    features: list | None = None


class CallerClock:
    """Resolve same-file definitions first, then unique external definitions."""
    windows = (16, 64, 256, 1024, 4096)

    def __init__(self, database, *, trace_ticks=False):
        self.trace_ticks = trace_ticks
        self.tick_callers = {}
        self.db = sqlite3.connect(database)
        self.active = {}
        self.externals = defaultdict(set)
        self.callers = defaultdict(set)
        self.history = defaultdict(SiteHistory)
        self.files = defaultdict(set)

    @lru_cache(maxsize=1024)
    def definitions(self, oid):
        if oid == "0" * 40:
            return {}
        data, = self.db.execute("select data from blobs where oid=?", (oid,)).fetchone()
        defs = json.loads(zlib.decompress(data))
        # Conditional duplicate definitions cannot be uniquely matched by path/name.
        result = {}
        for row in defs:
            name = row[0]
            result[name] = None if name in result else row
        return {k: v for k,v in result.items() if v is not None}

    def target(self, path, name):
        local = path, name
        if local in self.active:
            return local
        candidates = self.externals.get(name, ())
        return next(iter(candidates)) if len(candidates) == 1 else None

    def remove(self, key):
        version = self.active.pop(key)
        source = version.source
        if not source[4]:
            self.externals[key[1]].discard(key)
        for called in source[5]:
            self.callers[called].discard(key)
        self.files[key[0]].discard(key)
        self.history[key].lifetimes.append(version.ticks)
        return version

    def introduce(self, key, source, seq):
        self.active[key] = Version(source, seq)
        if not source[4]:
            self.externals[key[1]].add(key)
        for called in source[5]:
            self.callers[called].add(key)
        self.files[key[0]].add(key)

    def context(self, key, seq, changed, referenced):
        hist = self.history[key]
        source = self.active[key].source
        recent = list(hist.lifetimes)
        users = [k for k in self.callers.get(key[1], ()) if self.target(k[0],key[1]) == key]
        ages = [seq-self.history[k].edits[-1] for k in users if self.history[k].edits]
        values = [len(users),len(source[5]),source[2]-source[1],source[4],len(changed),
                  sum(k[0]==key[0] for k in changed),int(key in referenced),
                  sum(k in changed for k in users), len(hist.edits), len(hist.calls),
                  recent[-1] if recent else 0, np.mean(recent[-3:]) if recent else 0,
                  np.mean(recent) if recent else 0, np.max(recent) if recent else 0,
                  np.min(ages) if ages else 0, np.median(ages) if ages else 0]
        for series in (hist.calls, hist.edits):
            values.extend(seq-series[-k] if len(series)>=k else 0 for k in (1,2,4,8))
        for window in self.windows:
            calls = len(hist.calls)-bisect_left(hist.calls,seq-window)
            edits = len(hist.edits)-bisect_left(hist.edits,seq-window)
            values.extend([calls,edits,(calls+1)/(edits+1),sum(age<=window for age in ages)])
        return list(map(float,values))

    def advance(self, seq, changes, requested, learn_history):
        newborn = {}
        changed = set()
        ended = []
        positions = {}
        for path, oid in changes:
            next_defs = self.definitions(oid)
            old_names = {k[1] for k in self.files[path]}
            for name in old_names | next_defs.keys():
                key = path,name
                new = next_defs.get(name)
                old = self.active.get(key)
                if new and path in requested:
                    positions[path,new[1]] = key
                if old and new and old.source[3]==new[3]:
                    continue
                changed.add(key)
                if old:
                    ended.append((key,self.remove(key)))
                if new:
                    newborn[key] = new
        for key, source in newborn.items():
            self.introduce(key,source,seq)
        referenced = set()
        self.tick_callers = {}
        for key, source in newborn.items():
            for name in source[5]:
                target = self.target(key[0], name)
                if target is not None:
                    referenced.add(target)
                    if self.trace_ticks and target not in newborn:
                        self.tick_callers.setdefault(target, set()).add(key)
        features = {}
        for path, offsets in requested.items():
            for offset in offsets:
                key = positions.get((path,offset))
                if key is not None:
                    features[path,offset] = self.context(key,seq,changed,referenced)
        if learn_history:
            for key, source in newborn.items():
                self.active[key].features = features.get((key[0],source[1]))
                if self.active[key].features is None:
                    self.active[key].features = self.context(key,seq,changed,referenced)
        for key in changed:
            self.history[key].edits.append(seq)
        for key in referenced:
            self.history[key].calls.append(seq)
            if key not in newborn:
                self.active[key].ticks += 1
        return features, ended
