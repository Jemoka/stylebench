"""C function and written call anchors, independent of a repository snapshot."""
import hashlib
from dataclasses import dataclass
from typing import NamedTuple

from tree_sitter import Parser, Query, QueryCursor
from stylebench.utils import EXT_TO_LANGUAGE

GRAMMAR = EXT_TO_LANGUAGE[".c"]
CAPTURES = Query(GRAMMAR, "(function_definition) @definition (call_expression) @call")


@dataclass(frozen=True)
class Definition:
    start: int
    end: int
    name_at: int
    name: str
    text_hash: bytes
    body_hash: bytes


class ParsedBlob(NamedTuple):
    definitions: list[Definition]
    calls: list[tuple[int, int, str, int | None]]
    has_errors: bool


def parse_blob(source: bytes) -> ParsedBlob:
    """Extract function definitions and written call sites at byte offsets in the original blob."""
    tree = Parser(GRAMMAR).parse(source)
    nodes = QueryCursor(CAPTURES).captures(tree.root_node)
    functions = []
    for node in sorted(nodes.get("definition", []), key=lambda n: n.start_byte):
        name = node.child_by_field_name("declarator")
        while name and name.type != "identifier":
            child = name.child_by_field_name("declarator")
            if child is None and name.type == "parenthesized_declarator" and name.named_children:
                child = name.named_children[0]
            name = child
        body = node.child_by_field_name("body")
        if name and body:
            functions.append(Definition(node.start_byte, node.end_byte, name.start_byte,
                                        name.text.decode("utf-8", "replace"), hashlib.sha256(node.text).digest(),
                                        hashlib.sha256(body.text).digest()))
    calls = []
    for node in sorted(nodes.get("call", []), key=lambda n: n.start_byte):
        callee = node.child_by_field_name("function")
        if callee is None:
            continue
        owner = node.parent
        while owner and owner.type != "function_definition":
            owner = owner.parent
        calls.append((callee.start_byte, callee.end_byte, callee.text.decode("utf-8", "replace"),
                      owner.start_byte if owner else None))
    return ParsedBlob(functions, calls, tree.root_node.has_error or len(functions) != len(nodes.get("definition", [])))
