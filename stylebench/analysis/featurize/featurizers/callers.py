"""Count direct incoming calls to C function definitions."""

import os
import subprocess

from tree_sitter import Parser, Query, QueryCursor

from stylebench.analysis.featurize.base import FeaturizationEngine
from stylebench.ast import Hunk
from stylebench.lsp.c import CUsageProvider
from stylebench.utils import read_blobs


class DirectCallerCount(FeaturizationEngine[int]):
    """Count distinct C caller functions whose calls resolve to a pinned definition."""

    NAME = "callers"
    _calls = Query(CUsageProvider.grammar, "(call_expression function: (identifier) @name)")

    def __init__(self, provider: CUsageProvider) -> None:
        super().__init__()
        self._provider = provider
        self._parser = Parser(provider.grammar)

    def __call__(self, hunk: Hunk) -> int:
        repo, revision = hunk.repo, hunk.revision
        key = os.fsencode(f"{revision}:{hunk.path}")
        source = read_blobs(repo, [key])[key]
        body = self._parser.parse(source).root_node.named_descendant_for_byte_range(hunk.start_byte, hunk.end_byte)
        if body is None or body.type != "function_definition":
            raise ValueError("DirectCallerCount requires a complete C function definition")
        declarator = body.child_by_field_name("declarator")
        while declarator is not None and declarator.type != "identifier":
            declarator = declarator.child_by_field_name("declarator")
        # Macro-defined names and parser recovery can lack a direct identifier.
        name = declarator.text if declarator is not None else None
        if not name:
            return 0

        callers = set()
        matches = subprocess.run(
            ["git", "grep", "-z", "-l", "-w", "-F", "-e", os.fsdecode(name), revision, "--", "*.c", "*.h"],
            cwd=repo, stdout=subprocess.PIPE,
        )
        if matches.returncode not in (0, 1):
            matches.check_returncode()
        for blob, contents in read_blobs(repo, matches.stdout.split(b"\0")[:-1]).items():
            path = os.fsdecode(blob.split(b":", 1)[1])
            root = self._parser.parse(contents).root_node
            for ident in QueryCursor(self._calls).captures(root).get("name", []):
                if ident.text != name:
                    continue
                call = ident.parent
                caller = call.parent
                while caller is not None and caller.type != "function_definition":
                    caller = caller.parent
                if caller is None or (path, caller.start_byte) in callers:
                    continue
                site = hunk.model_copy(update=dict(path=path, start_byte=ident.start_byte,
                                                   end_byte=ident.end_byte, code=ident.text.decode(errors="surrogateescape")))
                if any((target.path, target.start_byte, target.end_byte) ==
                       (hunk.path, hunk.start_byte, hunk.end_byte) for target in self._provider.provide(site)):
                    callers.add((path, caller.start_byte))
        return len(callers)
