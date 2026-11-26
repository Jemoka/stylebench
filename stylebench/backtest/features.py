"""Measure source and direct callers in one function's entry snapshot."""

import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tree_sitter import Parser, Query, QueryCursor

from stylebench.ast import Hunk
from stylebench.lsp.c import CUsageProvider
from stylebench.utils import read_blobs

GRAMMAR = CUsageProvider.grammar
DIRECT_CALL = Query(GRAMMAR, "(call_expression function: (identifier) @name)")
BRANCH = Query(GRAMMAR, """
[(if_statement) (for_statement) (while_statement) (do_statement)
 (conditional_expression) (case_statement value: (_))
 (binary_expression operator: ["&&" "||"])] @branch
""")


def entry_features(hunk: Hunk, provider: CUsageProvider) -> dict:
    """Resolve same-named direct call sites and count their distinct enclosing bodies."""
    repo, revision = hunk.repo, hunk.revision
    key = os.fsencode(f"{revision}:{hunk.path}")
    source = read_blobs(repo, [key])[key]
    parser = Parser(GRAMMAR)
    body = parser.parse(source).root_node.named_descendant_for_byte_range(hunk.start_byte, hunk.end_byte)
    declarator = body.child_by_field_name("declarator")
    while declarator is not None and declarator.type != "identifier":
        declarator = declarator.child_by_field_name("declarator")
    # Macro-defined names and parser recovery can lack a direct identifier.
    name = declarator.text if declarator is not None else None
    callers = set()
    if name:
        matches = subprocess.run(
            ["git", "grep", "-z", "-l", "-w", "-F", "-e", os.fsdecode(name), revision, "--", "*.c", "*.h"],
            cwd=repo, stdout=subprocess.PIPE,
        )
        if matches.returncode not in (0, 1):
            matches.check_returncode()
        for blob, contents in read_blobs(repo, matches.stdout.split(b"\0")[:-1]).items():
            path = os.fsdecode(blob.split(b":", 1)[1])
            root = parser.parse(contents).root_node
            for ident in QueryCursor(DIRECT_CALL).captures(root).get("name", []):
                if ident.text != name:
                    continue
                call = ident.parent
                caller = call.parent
                while caller is not None and caller.type != "function_definition":
                    caller = caller.parent
                if caller is None or (path, caller.start_byte) in callers:
                    continue
                site = hunk.model_copy(update=dict(path=path, start_byte=ident.start_byte,
                                                   end_byte=ident.end_byte, code=ident.text.decode()))
                if any((target.path, target.start_byte, target.end_byte) ==
                       (hunk.path, hunk.start_byte, hunk.end_byte) for target in provider.provide(site)):
                    callers.add((path, caller.start_byte))
    timestamp = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", revision], cwd=repo))
    since = datetime.fromtimestamp(timestamp, timezone.utc) - timedelta(days=90)
    churn = subprocess.check_output(
        ["git", "log", "--first-parent", "--format=%H", f"--since={since.isoformat()}",
         f"--until=@{timestamp}", revision + "^", "--", hunk.path], cwd=repo,
    )
    before = source[:hunk.start_byte]
    after = source[hunk.end_byte:]
    return dict(callers=len(callers), lines=len(hunk.code.splitlines()),
                complexity=1 + len(QueryCursor(BRANCH).captures(body).get("branch", [])),
                subsystem=Path(hunk.path).parts[0], position=before.count(b"\n") / max(1, len(source.splitlines())),
                churn=len(churn.splitlines()), code=hunk.code,
                before=b"\n".join(before.splitlines()[-16:]).decode(errors="replace"),
                after=b"\n".join(after.splitlines()[:16]).decode(errors="replace"))
