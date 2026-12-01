"""Build the extraction manifest shared by the miner and dataset publisher."""
import platform
from importlib.metadata import version

from stylebench.utils import git_output
from .repository import RepositoryHistory
from .utils import identity


def manifest(history: RepositoryHistory) -> dict:
    """Describe the pinned interval, extraction settings and deterministic archive ID."""
    data = dict(schema_version=1, repo=history.repo, tip=history.tip, start=history.start,
                cutoff=history.tip, traversal="first-parent, inclusive", range_units="zero-based half-open lines",
                anchor_units="zero-based half-open bytes", languages={"c": [".c", ".h"]},
                lineage_matching="unique path/name across Git renames, then exact source, then same-file body",
                parser={"tree-sitter": version("tree-sitter"), "tree-sitter-c": version("tree-sitter-c")},
                resolver={"libclang": version("libclang"), "host": [platform.system(), platform.machine()],
                          "args": ["-x", "c", "-std=gnu11", "-I<root>"],
                          "units": "regular .c and .h files; regular tracked files available as includes"},
                git_object_format=git_output(history.folder, "rev-parse", "--show-object-format").decode().strip())
    data["archive_id"] = identity(data)
    return data
