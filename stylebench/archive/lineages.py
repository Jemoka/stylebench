"""Match definitions across adjacent snapshots, confining uncertainty to affected definitions."""
from collections import defaultdict
from dataclasses import dataclass

from .snapshot import SnapshotChange, SnapshotFiles
from .syntax import Definition
from .utils import anchor, identity


@dataclass(frozen=True)
class _Version:
    definition: Definition
    lineage: str
    hunk: str


def advance_lineages(versions: dict, repo: str, commit: str, snapshot: SnapshotFiles,
                     change: SnapshotChange, *, baseline: bool) -> list[dict]:
    """Update live versions in place and return this commit's definition events."""
    old = {loc: value for loc, value in versions.items() if loc[0] in change.paths}
    new = {(path, d.start): d for path in change.paths if path in snapshot.syntax
           for d in snapshot.syntax[path].definitions}
    destinations = change.destinations
    damaged = {p for p in change.paths if p in snapshot.syntax and snapshot.syntax[p].has_errors}
    damaged.update(p for p in destinations.values() if p not in snapshot.syntax)
    unmatched_old, unmatched_new = set(old), set(new)
    pairs = {}
    rules = (
        (lambda k, d: (destinations.get(k[0], k[0]), d.name), lambda k, d: (k[0], d.name)),
        (lambda k, d: d.text_hash, lambda k, d: d.text_hash),
        (lambda k, d: (destinations.get(k[0], k[0]), d.body_hash), lambda k, d: (k[0], d.body_hash)),
    )
    for old_key, new_key in rules:
        left = _unique_locations((old_key(loc, old[loc].definition), loc) for loc in unmatched_old)
        right = _unique_locations((new_key(loc, new[loc]), loc) for loc in unmatched_new)
        for key in left.keys() & right.keys():
            pairs[right[key]] = left[key]
            unmatched_old.remove(left[key])
            unmatched_new.remove(right[key])

    for loc in old:
        del versions[loc]
    events = []
    for loc, definition in sorted(new.items()):
        src = anchor(snapshot.files[loc[0]], definition.start, definition.end)
        src.update(kind="function", name=definition.name)
        previous = old[pairs[loc]] if loc in pairs else None
        lineage = previous.lineage if previous else identity(repo, commit, src)
        same = previous and previous.definition.text_hash == definition.text_hash
        hunk = previous.hunk if same else identity(lineage, commit, src)
        versions[loc] = _Version(definition, lineage, hunk)
        event = dict(lineage_id=lineage, source=src)
        if not previous:
            event.update(op="present_at_start" if baseline else "introduce", hunk_id=hunk)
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
    return events


def _unique_locations(key_locations):
    """Index only keys that identify exactly one unmatched definition on this side."""
    groups = defaultdict(list)
    for key, location in key_locations:
        groups[key].append(location)
    return {key: locations[0] for key, locations in groups.items() if len(locations) == 1}
