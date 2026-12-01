"""Index direct C calls with libclang under a fixed GNU C11 build context."""
from collections import defaultdict
from pathlib import Path

from clang.cindex import CursorKind, Index, TranslationUnit, TranslationUnitLoadError


class Bindings:
    def __init__(self, workspace):
        self.workspace = workspace
        self.index = Index.create()
        self.units = {}

    def update(self, changed, paths, added):
        """Refresh edited inputs and dependents; a newly visible include can shadow an old header."""
        units = {p for p in paths if Path(p).suffix in (".c", ".h")}
        for path in self.units.keys() - units:
            del self.units[path]
        for path in sorted(units):
            previous = self.units.get(path)
            if previous and path not in changed and not added and not changed.intersection(previous[0]):
                continue
            try:
                tu = self.index.parse(str(self.workspace / path), args=["-x", "c", "-std=gnu11", "-I", str(self.workspace)],
                                      options=TranslationUnit.PARSE_INCOMPLETE)
            except TranslationUnitLoadError:
                self.units[path] = set(), {}, {}, [(4, "translation unit could not be loaded")]
                continue
            includes = set()
            for include in tu.get_includes():
                name = Path(include.include.name)
                if name.is_relative_to(self.workspace):
                    includes.add(name.relative_to(self.workspace).as_posix())
            targets, calls = {}, {}
            stack = list(tu.cursor.get_children())
            while stack:
                cursor = stack.pop()
                file = cursor.location.file
                if file is None:
                    continue
                name = Path(file.name)
                if not name.is_relative_to(self.workspace):
                    continue
                rel = name.relative_to(self.workspace).as_posix()
                if cursor.kind == CursorKind.FUNCTION_DECL and cursor.is_definition():
                    targets[(rel, cursor.location.offset)] = cursor.get_usr()
                if cursor.kind == CursorKind.CALL_EXPR:
                    ref = cursor.referenced
                    target = None
                    if ref is not None and ref.kind == CursorKind.FUNCTION_DECL:
                        target = ref.get_usr()
                    calls.setdefault((rel, cursor.extent.start.offset), set()).add(target)
                stack.extend(cursor.get_children())
            diagnostics = sorted({(d.severity, d.spelling.replace(str(self.workspace) + "/", ""))
                                  for d in tu.diagnostics if d.severity >= 3})
            self.units[path] = includes, targets, calls, diagnostics

    def references(self, files, syntax, versions):
        """Combine per-translation-unit observations, retaining ambiguous and unbound calls."""
        names = {(path, v.definition.name_at): v.lineage for (path, _), v in versions.items()}
        by_usr, sites = defaultdict(set), defaultdict(list)
        for unit, (_, targets, calls, _) in sorted(self.units.items()):
            for location, usr in targets.items():
                if location in names and usr:
                    by_usr[usr].add(names[location])
            for location, symbols in calls.items():
                sites[location].extend((unit, usr) for usr in symbols)
        refs = {}
        for path, (_, calls, _) in syntax.items():
            for start, end, spelling, owner in calls:
                contexts = sites.get((path, start), [])
                matches = sorted({lineage for _, usr in contexts for lineage in by_usr.get(usr, ())})
                resolved = len(matches) == 1 and all(by_usr.get(usr) for _, usr in contexts)
                caller = versions.get((path, owner))
                refs[(path, start, end)] = dict(
                    source=dict(path=path, blob=files[path]["oid"], bytes=[start, end], language="c"),
                    enclosing_lineage=caller.lineage if caller else None, written_name=spelling,
                    kind="call", target_lineage=matches[0] if resolved else None,
                    resolution="resolved" if resolved else "ambiguous" if matches else "unresolved",
                    candidates=matches, contexts=sorted({u for u, _ in contexts}))
        return refs
