import uuid
from enum import Enum
from pathlib import Path
from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, Field
from tree_sitter import Node

from stylebench.utils import resolve_revision


class Scope(Enum):
    GLOBAL = "global"
    CLASS = "class"
    METHOD = "method"
    FUNCTION = "function"
    EXPRESSION = "expression"


class Hunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique identifier for the AST node")
    scope: Scope = Field(description="Scope of the AST node")
    code: str = Field(description="Code of the AST node")
    repo: Annotated[Path, AfterValidator(Path.resolve)] = Field(description="Path to the source repository")
    revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", description="Resolved Git commit ID")
    path: str = Field(description="Repository-relative source path")
    start_byte: int
    end_byte: int

    def digest(self, level: int = 0) -> str:
        """Return ordered source excerpts for embedding a hunk pinned at entry.

        Level 0 uses the enclosing function. Level 1 adds its first-parent edit
        and level 2 follows relationships involving that edit.
        """
        from stylebench.context.digest import digest

        return digest(self, level)

    def __contains__(self, other: object) -> bool:
        """Check whether this hunk encloses another hunk in the same snapshot.

        Args:
            other: Object to test for containment.

        Returns:
            True if both hunks share a repository, commit, and path, and this
            hunk contains the other's entire byte range. Equal ranges qualify.
        """
        return (
            isinstance(other, Hunk)
            and self.repo == other.repo
            and self.revision == other.revision
            and self.path == other.path
            and self.start_byte <= other.start_byte
            and other.end_byte <= self.end_byte
        )

    @classmethod
    def from_range(cls, root: Node, start: int, end: int, path: str, repo: Path, revision: str) -> Self:
        """Round a byte range to its enclosing statement or definition.

        Args:
            root: Tree-sitter node containing the range.
            start: Inclusive byte offset in the file.
            end: Exclusive byte offset. An empty range marks a deletion point.
            path: Repository-relative path to the source file.
            repo: Source repository containing the file.
            revision: Full commit hash of the source snapshot.

        Returns:
            A hunk pinned to the selected syntax unit, with its code and scope.
        """
        node = root.named_descendant_for_byte_range(start, end) or root
        # A deletion at a definition's opening byte belongs to its enclosing scope.
        while node != root and start == end == node.start_byte:
            node = node.parent
        if node.type == "decorated_definition":
            node = node.child_by_field_name("definition")
        elif node.type == "type_definition":
            node = node.child_by_field_name("type") or node
        scope = Scope.GLOBAL
        while node.parent:
            if node.type in {"class_definition", "struct_specifier", "union_specifier"}:
                scope = Scope.CLASS
                if node.parent.type in {"decorated_definition", "type_definition"}:
                    node = node.parent
                break
            if node.type == "function_definition":
                if node.parent.type == "decorated_definition":
                    node = node.parent
                parent = node.parent
                scope = Scope.FUNCTION
                if parent.type == "block" and parent.parent.type == "class_definition":
                    scope = Scope.METHOD
                break
            # A C compound_statement is the brace-delimited body of its owner.
            if node.type == "declaration" or (
                node.type.endswith("_statement") and node.type != "compound_statement"
            ):
                scope = Scope.EXPRESSION
                break
            if node == root or node.parent.type in {"module", "translation_unit"}:
                break
            node = node.parent

        return cls(
            scope=scope, code=node.text.decode(errors="surrogateescape"), path=path, repo=repo, revision=revision,
            start_byte=node.start_byte, end_byte=node.end_byte,
        )

    def repin(self, revision: str) -> Hunk | None:
        """Locate this unchanged syntax unit in another snapshot, preserving its ID.

        This compares the two snapshots. Walk consecutive commits to detect
        an intervening edit, including one that a later commit reverts.

        Args:
            revision: Git revision to search in this hunk's repository.

        Returns:
            A copy pinned to the destination commit, with its updated path and
            byte range. Returns None if the unit changed, disappeared, or could
            not be matched unambiguously.

        Raises:
            subprocess.CalledProcessError: Git could not resolve the revision
                or read the objects needed to compare the snapshots.
        """
        from stylebench.diff import Diff

        commit = resolve_revision(self.repo, revision)
        return Diff(self.repo, self.revision, commit).repin(self)


HunkSet = list[Hunk]


class Survival(BaseModel):
    """Incoming-call count over one observed lifetime of a hunk."""

    hunk: Hunk = Field(description="Hunk pinned at its first sighting in the window")
    repo: Path = Field(description="Path to the source repository")
    start: str = Field(description="First commit in the window where the hunk was observed")
    end: str | None = Field(default=None, description="First death commit, or None if censored")
    number: int = Field(default=0, ge=0, description="Number of surviving commits with a changed caller")
