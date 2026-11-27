"""Match unchanged syntax units across a pair of Git snapshots."""

import os
import subprocess
from bisect import bisect_right
from pathlib import Path

from tree_sitter import Parser
from unidiff import PatchSet

from stylebench.ast import Hunk
from stylebench.utils import EXT_TO_LANGUAGE, line_offsets, read_blobs


class Diff:
    """Share file changes and parsed blobs for hunks crossing the same revisions."""

    def __init__(self, repo: Path, start: str, end: str):
        """Index Git changes by original path.

        Args:
            repo: Absolute path to the source repository.
            start: Resolved commit containing the input hunks.
            end: Resolved destination commit.
        """
        self.repo = repo
        self.start = start
        self.end = end
        self._changes = {}
        self._files = {}
        if start == end:
            return
        changes = subprocess.check_output([
            "git", "diff", "--raw", "--no-abbrev", "--find-renames", "-z", start, end, "--",
        ], cwd=repo)
        fields = iter(changes.split(b"\0")[:-1])
        for header in fields:
            _, _, old_blob, new_blob, status = header.split()
            path = os.fsdecode(next(fields))
            target = os.fsdecode(next(fields)) if status.startswith((b"R", b"C")) else path
            if not status.startswith(b"C"):
                self._changes[path] = (target, old_blob, new_blob, status)

    def repin(self, hunk: Hunk) -> Hunk | None:
        """Find an unchanged hunk at the destination commit.

        Args:
            hunk: Syntax unit pinned to the starting snapshot.

        Returns:
            An updated pin preserving the input ID, or None if the unit
            disappeared, changed, or cannot be identified unambiguously.

        Raises:
            ValueError: The hunk belongs to another snapshot.
            subprocess.CalledProcessError: Git could not read a blob or diff.
        """
        if (hunk.repo, hunk.revision) != (self.repo, self.start):
            raise ValueError("Hunk must belong to the starting snapshot")
        pinned = hunk.model_copy(update={"revision": self.end})
        change = self._changes.get(hunk.path)
        if change is None:
            return pinned
        path, old_blob, new_blob, status = change
        if status in {b"D", b"T"}:
            return None
        language = EXT_TO_LANGUAGE.get(Path(path).suffix)
        if language is None or language != EXT_TO_LANGUAGE.get(Path(hunk.path).suffix):
            return None
        pinned.path = path
        if old_blob == new_blob:
            return pinned

        if path not in self._files:
            diff = subprocess.check_output([
                "git", "diff", "--no-color", "--no-ext-diff", "--no-textconv", "--unified=0", old_blob, new_blob,
            ], cwd=self.repo)
            patch, = PatchSet(diff.decode("utf-8", errors="surrogateescape"))
            if patch.is_binary_file:
                self._files[path] = None
            else:
                blobs = read_blobs(self.repo, [old_blob, new_blob])
                new = blobs[new_blob]
                self._files[path] = (patch, new, line_offsets(blobs[old_blob]), line_offsets(new),
                                     Parser(language).parse(new).root_node)
        file = self._files[path]
        if file is None:
            return None
        patch, new, rows, offsets, root = file
        row = bisect_right(rows, hunk.start_byte) - 1
        column = hunk.start_byte - rows[row]
        new_row = row
        code = hunk.code.encode(errors="surrogateescape")
        for edit in patch:
            first = edit.source_start - int(edit.source_length > 0)
            if first + edit.source_length <= row:
                new_row += edit.target_length - edit.source_length
            elif first <= row:
                if not edit.target_length:
                    return None
                # Two identical occurrences in a rewritten region cannot be identified by text alone.
                removed = "".join(line.value for line in edit if line.is_removed).encode("utf-8", "surrogateescape")
                if removed.count(code) > 1:
                    return None
                first = edit.target_start - 1
                limit = offsets[first + edit.target_length] - 1 + len(code)
                start = new.find(code, offsets[first], limit)
                if start < 0 or new.find(code, start + 1, limit) >= 0:
                    return None
                break
        else:
            start = offsets[new_row] + column
        end = start + len(code)
        if new[start:end] != code:
            return None
        node = root.named_descendant_for_byte_range(start, end)
        if node is None or (node.start_byte, node.end_byte) != (start, end):
            return None
        candidate = hunk.from_range(node, start, end, pinned.path, self.repo, self.end)
        if candidate.scope != hunk.scope or (candidate.start_byte, candidate.end_byte) != (start, end):
            return None
        pinned.start_byte, pinned.end_byte = start, end
        return pinned
