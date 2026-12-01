"""Shared language grammars, source offsets, and Git object reads."""

import os
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import accumulate

import tree_sitter_c
import tree_sitter_python
from tree_sitter import Language

# mapping between extensions to treesitter languages
EXT_TO_LANGUAGE = {
    ".c": Language(tree_sitter_c.language()),
    ".h": Language(tree_sitter_c.language()),
    ".py": Language(tree_sitter_python.language()),
}


def line_offsets(source: bytes) -> list[int]:
    """Index the starting byte of each line, including a final sentinel.

    Args:
        source: File contents as stored in Git.

    Returns:
        Byte offsets starting at zero, ending one byte past the file length.
    """
    return list(accumulate((len(line) + 1 for line in source.split(b"\n")), initial=0))


def resolve_revision(repo: os.PathLike | str, revision: str) -> str:
    """Resolve a Git revision to a commit in the given repository.

    Args:
        repo: Path to the repository in which to resolve the revision.
        revision: Commit ID, ref, or revision expression such as HEAD~1.

    Returns:
        The full commit hash.

    Raises:
        subprocess.CalledProcessError: Git could not resolve revision to a commit.
    """
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=repo, text=True,
    ).strip()


def read_blobs(repo: os.PathLike | str, objects: Iterable[bytes]) -> dict[bytes, bytes]:
    """Read distinct Git blobs in one batch, using their exact byte lengths.

    Args:
        repo: Repository containing the objects.
        objects: Blob IDs or encoded revision:path expressions.

    Returns:
        Blob contents keyed by the original object expressions.

    Raises:
        ValueError: An expression does not resolve to a blob.
        subprocess.CalledProcessError: Git could not read the objects.
    """
    keys = dict.fromkeys(objects)
    if not keys:
        return {}
    output = subprocess.check_output(["git", "cat-file", "--batch", "-Z"], cwd=repo,
                                     input=b"\0".join(keys) + b"\0")
    blobs = {}
    pos = 0
    for key in keys:
        header_end = output.index(b"\0", pos)
        header = output[pos:header_end].split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Expected a Git blob for {os.fsdecode(key)!r}")
        end = header_end + 1 + int(header[2])
        blobs[key] = output[header_end + 1:end]
        pos = end + 1
    return blobs


def git_output(folder: Path, *args: str) -> bytes:
    """Read stdout from a Git command in folder, raising on failure."""
    return subprocess.check_output(["git", *args], cwd=folder)


@contextmanager
def open_blob_reader(folder: Path) -> Iterator[Callable[[str], bytes]]:
    """Keep one Git process for exact-length object reads across the history."""
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=folder, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        def read(oid):
            process.stdin.write(oid.encode("ascii") + b"\n")
            process.stdin.flush()
            header = process.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
                raise ValueError(f"Expected a Git blob for {oid}")
            size = int(header[2])
            data = process.stdout.read(size)
            if len(data) != size or process.stdout.read(1) != b"\n":
                raise IOError(f"Incomplete blob {oid}")
            return data
        try:
            yield read
        finally:
            process.stdin.close()
            process.stdout.close()
