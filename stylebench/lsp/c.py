from tree_sitter import Node, Query

from stylebench.utils import EXT_TO_LANGUAGE
from stylebench.lsp.base import UsageProvider


class CUsageProvider(UsageProvider):
    """Resolve calls in C hunks to function bodies visible to clangd."""

    language_id = "c"
    command = ("clangd", "--offset-encoding=utf-8", "--log=error")
    grammar = EXT_TO_LANGUAGE[".c"]
    calls = Query(grammar, "(call_expression function: (_) @callee)")

    @property
    def _options(self):
        return {"fallbackFlags": [f"-I{self._workspace}"]}

    def _callee_name(self, expression: Node) -> Node | None:
        while expression.type in {"parenthesized_expression", "pointer_expression"} and expression.named_children:
            expression = expression.named_children[-1]
        if expression.type == "field_expression":
            return expression.child_by_field_name("field")
        return expression if expression.type == "identifier" else None

    def _function_body(self, name: Node) -> Node | None:
        body = name
        while body.parent and (body.parent.child_by_field_name("declarator") == body
                               or body.parent.type == "parenthesized_declarator"):
            body = body.parent
        return body if body.type == "function_definition" else None
