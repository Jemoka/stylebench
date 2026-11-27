"""
parse.py
Parse hunks of code from a repo into reasonable sizes
"""

import os
import subprocess
from itertools import groupby
from pathlib import Path
from typing import Literal

from tree_sitter import Parser, Query, QueryCursor
from unidiff import PatchSet

from stylebench.ast import Hunk, HunkSet
from stylebench.utils import EXT_TO_LANGUAGE, line_offsets, read_blobs, resolve_revision


HunkGranularity = Literal["syntax", "function"]


def parse(revision: str, repo: os.PathLike | str, *, base_revision: str | None = None,
          granularity: HunkGranularity = "syntax") -> list[HunkSet]:
    """Group changed units in revision, comparing to its first parent or an explicit base.

    Args:
        revision: Git revision whose source supplies the returned hunks.
        repo: Path to the source repository.
        base_revision: Revision to compare against. By default, use the first
            parent, or the empty tree for a root commit.
        granularity: With "syntax", return the enclosing syntax units for each
            diff hunk. With "function", return entire function or method
            definitions intersected by the changed lines, including edits to
            statements inside the definition.

    Returns:
        One group per Git diff hunk in supported files present at revision,
        in diff order. A group can be empty or contain several sibling units.

    Raises:
        subprocess.CalledProcessError: Git could not resolve a revision or
            read its diff or source.
    """
    if granularity not in ("syntax", "function"):
        raise ValueError(f"Unknown hunk granularity {granularity!r}")
    repo = Path(repo).resolve()
    commit = resolve_revision(repo, revision)
    flags = ["--patch", "--no-color", "--no-ext-diff", "--no-textconv"]
    if base_revision is None:
        command = ["show", "--format=", "--root", "--diff-merges=first-parent", *flags, commit]
    else:
        command = ["diff", *flags, resolve_revision(repo, base_revision), commit]
    diff = subprocess.check_output(["git", "-c", "core.quotePath=false", *command, "--"], cwd=repo)
    patch = PatchSet(diff.decode("utf-8", errors="surrogateescape"))

    files = [(file, os.fsencode(f"{commit}:{file.path}")) for file in patch
             if file and not file.is_removed_file and Path(file.path).suffix in EXT_TO_LANGUAGE]
    blobs = read_blobs(repo, (key for _, key in files))
    hunks = []
    for file, key in files:
        language = EXT_TO_LANGUAGE[Path(file.path).suffix]
        source = blobs[key]
        root = Parser(language).parse(source).root_node
        offsets = line_offsets(source)

        if granularity == "function":
            cursor = QueryCursor(Query(language, "(function_definition) @body"))
            definitions = [
                body.parent if body.parent and body.parent.type == "decorated_definition" else body
                for body in cursor.captures(root).get("body", [])
            ]
        for change in file:
            row = change.target_start - 1 if change.target_length else change.target_start
            ranges = []
            diff_lines = (line for line in change if line.is_added or line.is_removed or line.is_context)
            for context, lines in groupby(diff_lines, key=lambda line: line.is_context):
                start = min(offsets[row], len(source))
                row += sum(line.is_added or line.is_context for line in lines)
                if context:
                    continue
                end = min(offsets[row], len(source))
                region = source[start:end]
                if granularity == "function":
                    ranges.append((start, end))
                elif region.strip():
                    ranges.append((end - len(region.lstrip()), start + len(region.rstrip())))
                elif start == end:
                    ranges.append((start, end))

            group: HunkSet = []
            hunks.append(group)
            if not ranges:
                continue
            if granularity == "function":
                for body in definitions:
                    if any(left < body.end_byte and right > body.start_byte for left, right in ranges):
                        group.append(Hunk.from_range(body, body.start_byte, body.end_byte, file.path, repo, commit))
                continue
            start, end = ranges[0][0], ranges[-1][1]
            node = root.named_descendant_for_byte_range(start, end) or root
            while node.parent and start == end == node.start_byte:
                node = node.parent
            if node.type in {"translation_unit", "module", "block"}:
                for child in node.named_children:
                    if any(left < child.end_byte and right > child.start_byte for left, right in ranges):
                        group.append(Hunk.from_range(child, child.start_byte, child.end_byte, file.path, repo, commit))
            else:
                group.append(Hunk.from_range(root, start, end, file.path, repo, commit))
    return hunks
