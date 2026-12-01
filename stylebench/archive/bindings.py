"""Index direct C calls with libclang under a fixed GNU C11 build context."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import local

from clang.cindex import CursorKind, Index, TranslationUnit, TranslationUnitLoadError

from .cursors import iter_reference_cursors
from .snapshot import SnapshotChange, SnapshotFiles
from .utils import anchor


@dataclass
class _TranslationUnit:
    includes: set
    definitions: dict
    calls: dict
    diagnostics: list


class CallResolver:
    """Resolve a snapshot's call sites, reusing unaffected translation units between commits."""

    def __init__(self, workspace: Path, *, map_units=map):
        self._workspace = workspace
        self._map_units = map_units
        self._thread = local()
        self._thread.index = Index.create()
        self._units = {}

    def resolve(self, snapshot: SnapshotFiles, versions: dict, change: SnapshotChange) -> dict:
        """Refresh affected units and return references keyed by their use-site byte ranges."""
        units = {p for p in snapshot.files if Path(p).suffix in (".c", ".h")}
        for path in self._units.keys() - units:
            del self._units[path]
        pending = []
        for path in sorted(units):
            previous = self._units.get(path)
            if (previous and path not in change.paths and not change.added_files
                    and not change.paths.intersection(previous.includes)):
                continue
            pending.append(path)
        self._units.update(zip(pending, self._map_units(self._parse_unit, pending), strict=True))
        names = {(path, v.definition.name_at): v.lineage for (path, _), v in versions.items()}
        by_usr, sites = defaultdict(set), defaultdict(list)
        for unit, parsed in sorted(self._units.items()):
            for location, usr in parsed.definitions.items():
                if location in names and usr:
                    by_usr[usr].add(names[location])
            for location, symbols in parsed.calls.items():
                sites[location].extend((unit, usr) for usr in symbols)
        refs = {}
        for path, parsed in snapshot.syntax.items():
            for start, end, spelling, owner in parsed.calls:
                contexts = sites.get((path, start), [])
                matches = sorted({lineage for _, usr in contexts for lineage in by_usr.get(usr, ())})
                resolved = len(matches) == 1 and all(by_usr.get(usr) for _, usr in contexts)
                caller = versions.get((path, owner))
                refs[(path, start, end)] = dict(
                    source=anchor(snapshot.files[path], start, end),
                    enclosing_lineage=caller.lineage if caller else None, written_name=spelling,
                    kind="call", target_lineage=matches[0] if resolved else None,
                    resolution="resolved" if resolved else "ambiguous" if matches else "unresolved",
                    candidates=matches, contexts=sorted({u for u, _ in contexts}))
        return refs

    @property
    def diagnostics(self) -> list[dict]:
        return [dict(unit=path, severity=level, message=message)
                for path, unit in sorted(self._units.items()) for level, message in unit.diagnostics]

    def _parse_unit(self, path: str) -> _TranslationUnit:
        if path.startswith("./"):
            return _TranslationUnit(set(), {}, {}, [(4, "non-UTF-8 Git path cannot be passed to libclang")])
        if not hasattr(self._thread, "index"):
            self._thread.index = Index.create()
        try:
            tu = self._thread.index.parse(
                str(self._workspace / path), args=["-x", "c", "-std=gnu11", "-I", str(self._workspace)],
                options=TranslationUnit.PARSE_INCOMPLETE,
            )
        except TranslationUnitLoadError:
            return _TranslationUnit(set(), {}, {}, [(4, "translation unit could not be loaded")])
        includes = set()
        for include in tu.get_includes():
            name = Path(include.include.name)
            if name.is_relative_to(self._workspace):
                includes.add(name.relative_to(self._workspace).as_posix())
        targets, calls = {}, {}
        for cursor in iter_reference_cursors(tu, self._workspace):
            rel = Path(cursor.location.file.name).relative_to(self._workspace).as_posix()
            if cursor.kind == CursorKind.FUNCTION_DECL:
                targets[(rel, cursor.location.offset)] = cursor.get_usr()
            if cursor.kind == CursorKind.CALL_EXPR:
                ref = cursor.referenced
                target = None
                if ref is not None and ref.kind == CursorKind.FUNCTION_DECL:
                    target = ref.get_usr()
                calls.setdefault((rel, cursor.extent.start.offset), set()).add(target)
        diagnostics = sorted({(d.severity, d.spelling.replace(str(self._workspace) + "/", ""))
                              for d in tu.diagnostics if d.severity >= 3})
        return _TranslationUnit(includes, targets, calls, diagnostics)
