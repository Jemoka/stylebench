"""Match definitions across adjacent snapshots, confining uncertainty to affected definitions."""
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

from .syntax import Definition, anchor


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Version:
    definition: Definition
    lineage: str
    hunk: str


def advance(repo, commit, initial, files, old, new, destinations, damaged):
    """Return destination versions and ordered events for definitions in the changed files."""
    unmatched_old, unmatched_new = set(old), set(new)
    pairs = {}
    def match(old_key, new_key):
        left, right = defaultdict(list), defaultdict(list)
        for loc in unmatched_old:
            left[old_key(loc, old[loc].definition)].append(loc)
        for loc in unmatched_new:
            right[new_key(loc, new[loc])].append(loc)
        for key in left.keys() & right.keys():
            if len(left[key]) == len(right[key]) == 1:
                a, = left[key]
                b, = right[key]
                pairs[b] = a
                unmatched_old.remove(a)
                unmatched_new.remove(b)

    match(lambda k, d: (destinations.get(k[0], k[0]), d.name),
          lambda k, d: (k[0], d.name))
    match(lambda k, d: d.text_hash, lambda k, d: d.text_hash)
    match(lambda k, d: (destinations.get(k[0], k[0]), d.body_hash),
          lambda k, d: (k[0], d.body_hash))

    versions, events = {}, []
    for loc, definition in sorted(new.items()):
        src = anchor(files[loc[0]], definition.start, definition.end)
        src.update(kind="function", name=definition.name)
        previous = old[pairs[loc]] if loc in pairs else None
        lineage = previous.lineage if previous else identity(repo, commit, src)
        same = previous and previous.definition.text_hash == definition.text_hash
        hunk = previous.hunk if same else identity(lineage, commit, src)
        versions[loc] = Version(definition, lineage, hunk)
        event = dict(lineage_id=lineage, source=src)
        if not previous:
            event.update(op="present_at_start" if initial else "introduce", hunk_id=hunk)
        elif same:
            event.update(op="relocate", hunk_id=hunk)
        else:
            event.update(op="revise", old_hunk_id=previous.hunk, new_hunk_id=hunk)
        events.append(event)
    for loc in sorted(unmatched_old):
        version = old[loc]
        path = destinations.get(loc[0], loc[0])
        possible = [versions[k].lineage for k in sorted(unmatched_new)
                    if k[0] == path or new[k].text_hash == version.definition.text_hash]
        event = dict(lineage_id=version.lineage, hunk_id=version.hunk)
        if possible or path in damaged:
            event.update(op="tracking_lost", reason="coverage_gap" if path in damaged else "ambiguous_successor",
                         candidates=possible)
        else:
            event.update(op="delete")
        events.append(event)
    return versions, events
