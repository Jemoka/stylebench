"""Read syntax and first-parent file transitions from immutable Git objects."""
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from tree_sitter import Parser, Query, QueryCursor

from stylebench.utils import EXT_TO_LANGUAGE


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


@lru_cache(maxsize=16)
def transitions(repo, revision):
    fields = git(repo, "diff-tree", "--root", "--no-commit-id", "--first-parent", "-m",
                 "-M", "-r", "--raw", "--no-abbrev", "-z", revision).split(b"\0")
    # Compare explicitly against the first parent even for octopus merges.
    parents = git(repo, "rev-list", "--parents", "-n1", revision).split()
    if len(parents) > 2:
        fields = git(repo, "diff", "-M", "--raw", "--no-abbrev", "-z", parents[1], revision).split(b"\0")
    entries = iter(fields[:-1])
    changes = {}
    for header in entries:
        _, _, old, new, status = header.split()
        path = os.fsdecode(next(entries))
        target = os.fsdecode(next(entries)) if status.startswith((b"R", b"C")) else path
        changes[target] = (path, old, new)
    return changes


def ancestor(node, kinds):
    while node is not None and node.type not in kinds:
        node = node.parent
    return node


def name_of(node):
    name = node.child_by_field_name("name")
    if name:
        return name.text
    decl = node.child_by_field_name("declarator")
    while decl is not None and decl.type != "identifier":
        decl = decl.child_by_field_name("declarator")
    return decl.text if decl else b""


def text(value):
    return value.decode("utf-8", errors="replace")


class Source:
    def __init__(self, source, suffix):
        self.source = source
        grammar = EXT_TO_LANGUAGE[suffix]
        self.root = Parser(grammar).parse(source).root_node
        self.lines = source.split(b"\n")
        cursor = QueryCursor(Query(grammar, "(function_definition) @def"))
        self.definitions = {}
        for node in cursor.captures(self.root).get("def", []):
            self.definitions.setdefault(name_of(node), []).append(node)
        query = "(call function: (identifier) @call)" if suffix == ".py" else "(call_expression function: (identifier) @call)"
        self.calls = sorted(QueryCursor(Query(grammar, query)).captures(self.root).get("call", []),
                            key=lambda n: n.start_byte)

    def context_lines(self, line, body):
        """Keep the edited line and the enclosing control statement's header."""
        node = self.root.named_descendant_for_point_range((line, 0), (line, len(self.lines[line])))
        guard = ancestor(node, {"if_statement","for_statement","while_statement","switch_statement",
                                "case_statement","elif_clause","else_clause"})
        result = {line}
        if guard and guard.start_byte >= body.start_byte and guard.end_byte <= body.end_byte:
            condition = guard.child_by_field_name("condition")
            end = condition.end_point.row if condition else guard.start_point.row
            result.update(range(guard.start_point.row, min(end+1, guard.start_point.row+4)))
        return result


@lru_cache(maxsize=56)
def source_at(repo, oid, suffix):
    return Source(git(repo, "cat-file", "blob", oid), suffix)


def file_at(repo, revision, path):
    return source_at(repo, git(repo, "rev-parse", f"{revision}:{path}").strip(), Path(path).suffix)
