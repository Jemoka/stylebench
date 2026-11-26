from tree_sitter import Node, Query

from stylebench.utils import EXT_TO_LANGUAGE
from stylebench.lsp.base import UsageProvider


class PythonUsageProvider(UsageProvider):
    """Resolve calls to Python functions and methods with pylsp's Jedi plugin."""

    language_id = "python"
    command = ("pylsp",)
    grammar = EXT_TO_LANGUAGE[".py"]
    calls = Query(grammar, "(call function: (_) @callee)")
    # pylsp passes columns directly to Jedi, which counts Unicode code points.
    character_columns = True
    stub_suffixes = (".pyi",)

    @property
    def _settings(self):
        src = self._workspace / "src"
        if src.is_dir():
            return {"pylsp": {"plugins": {"jedi": {"extra_paths": [str(src)]}}}}
        return None

    def _callee_name(self, expression: Node) -> Node | None:
        while expression.type == "parenthesized_expression" and expression.named_child_count:
            expression = expression.named_children[0]
        if expression.type == "attribute":
            return expression.child_by_field_name("attribute")
        return expression if expression.type == "identifier" else None

    def _function_body(self, name: Node) -> Node | None:
        body = name.parent
        if body and body.type == "function_definition" and body.child_by_field_name("name") == name:
            return body
        return None
