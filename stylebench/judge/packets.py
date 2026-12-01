"""Rebuild the reviewer-visible before/after packet from immutable source blobs."""

import difflib
import gzip
import hashlib
import json
import subprocess
from functools import lru_cache


@lru_cache(maxsize=16)
def source(directory, repository, oid):
    packed = directory / "blobs" / (oid + ".gz")
    if packed.exists():
        raw = gzip.decompress(packed.read_bytes())
    else:
        repo = directory / (repository.replace("/", "--") + ".git")
        raw = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", oid])
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != oid:
        raise ValueError(f"Source does not match Git blob {oid}")
    return raw.decode("utf-8", errors="replace").splitlines()


def render(pair, directory, question):
    current, proposed = pair["sides"]
    sides = []
    functions = []
    for side in (current, proposed):
        lines = source(directory, side["repository"], side["blob"])
        start, end = side["start_line"], side["end_line"]
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"Invalid function bounds in {pair['key']}")
        functions.append(lines[start - 1 : end])
        sides.append(
            {
                "file": side["path"],
                "function_lines": [start, end],
                "text": "\n".join(lines),
            }
        )
    left, right = functions
    diff = []
    for op, left_start, left_end, right_start, right_end in difflib.SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        if op == "equal":
            diff.extend(" " + line for line in left[left_start:left_end])
        else:
            diff.extend("-" + line for line in left[left_start:left_end])
            diff.extend("+" + line for line in right[right_start:right_end])
    packet = {
        "repository": proposed["repository"],
        "path": proposed["path"],
        "region": proposed["symbol"],
        "full_function_diff": "\n".join(diff),
        "Current": sides[0],
        "Proposed": sides[1],
    }
    return question + "\n\n" + json.dumps(packet, ensure_ascii=False)
