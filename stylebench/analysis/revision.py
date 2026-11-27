"""Verify that tracking stopped at an edit to the original C function."""

import subprocess

from tree_sitter import Parser, Query, QueryCursor

from stylebench.ast import Hunk
from stylebench.utils import EXT_TO_LANGUAGE


class RevisionVerifier:
    def __init__(self) -> None:
        grammar = EXT_TO_LANGUAGE[".c"]
        self.parser = Parser(grammar)
        self.definitions = Query(grammar, "(function_definition) @body")

    def __call__(self, hunk: Hunk, stop: str) -> bool:
        snapshots = []
        original = hunk.code.encode(errors="surrogateescape")
        for rev in (stop + "^", stop):
            key = f"{rev}:{hunk.path}"
            source = subprocess.run(["git", "cat-file", "blob", key], cwd=hunk.repo,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if source.returncode:
                # Missing path permits a rename/deletion; other Git errors are fatal.
                if subprocess.check_output(["git", "ls-tree", rev, "--", hunk.path], cwd=hunk.repo):
                    source.check_returncode()
                return False
            root = self.parser.parse(source.stdout).root_node
            bodies = {}
            for body in QueryCursor(self.definitions).captures(root).get("body", []):
                name = body.child_by_field_name("declarator")
                while name is not None and name.type != "identifier":
                    name = name.child_by_field_name("declarator")
                if name is not None:
                    bodies.setdefault(name.text, []).append(body.text)
            snapshots.append(bodies)
        before, after = snapshots
        names = [name for name, bodies in before.items() if bodies == [original]]
        if len(names) != 1:
            return False
        candidates = after.get(names[0], [])
        return len(candidates) == 1 and candidates[0] != original
