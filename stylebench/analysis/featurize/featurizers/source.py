"""Compute structural measurements and context from a C source snapshot."""

import os
from pathlib import Path
from typing import TypedDict

from tree_sitter import Parser, Query, QueryCursor

from stylebench.analysis.featurize.base import FeaturizationEngine
from stylebench.ast import Hunk
from stylebench.utils import EXT_TO_LANGUAGE, read_blobs


class SourceFeatures(TypedDict):
    lines: int
    complexity: int
    subsystem: str
    position: float
    code: str
    before: str
    after: str


class CFunctionSource(FeaturizationEngine[SourceFeatures]):
    """Measure a C definition and gather the source lines surrounding it."""

    NAME = "source"
    _grammar = EXT_TO_LANGUAGE[".c"]
    _branches = Query(_grammar, """
        [(if_statement) (for_statement) (while_statement) (do_statement)
         (conditional_expression) (case_statement value: (_))
         (binary_expression operator: ["&&" "||"])] @branch
    """)

    def __init__(self) -> None:
        super().__init__()
        self._parser = Parser(self._grammar)

    def __call__(self, hunk: Hunk) -> SourceFeatures:
        key = os.fsencode(f"{hunk.revision}:{hunk.path}")
        source = read_blobs(hunk.repo, [key])[key]
        root = self._parser.parse(source).root_node
        body = root.named_descendant_for_byte_range(hunk.start_byte, hunk.end_byte)
        if body is None or body.type != "function_definition":
            raise ValueError("CFunctionSource requires a complete C function definition")
        before = source[:hunk.start_byte]
        after = source[hunk.end_byte:]
        return SourceFeatures(
            lines=len(hunk.code.splitlines()),
            complexity=1 + len(QueryCursor(self._branches).captures(body).get("branch", [])),
            subsystem=Path(hunk.path).parts[0],
            position=before.count(b"\n") / max(1, len(source.splitlines())),
            code=source[hunk.start_byte:hunk.end_byte].decode(errors="replace"),
            before=b"\n".join(before.splitlines()[-16:]).decode(errors="replace"),
            after=b"\n".join(after.splitlines()[:16]).decode(errors="replace"),
        )
