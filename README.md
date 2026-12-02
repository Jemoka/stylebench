# Stylebench

To reproduce the paper, see the [reproduction guide](reproduction/README.md). It includes the frozen data, CPU refits, figures, tables, and verification commands.

`ingest` takes local Git repositories and yields lists of JSON-serializable commit records. It pins HEAD once per repository and walks its first parents from oldest to newest. Each batch belongs to one repository. With multiple workers, batches from different repositories may interleave. When there are fewer repositories than workers, each repository can use its share of the worker budget to parse changed translation units concurrently before emitting the next commit.

```python
import json
import stylebench

for batch in stylebench.ingest(["repos/jq", "repos/zfs"], parallelism=2, batch_size=16):
    for commit in batch:
        print(json.dumps(commit))
```

To choose the observation interval, pass `stylebench.RepositoryHistory.pin(folder, name="jqlang/jq", start=start_sha, tip=tip_sha)` in the folder list. An omitted start selects the first-parent root. The baseline row materializes the whole starting snapshot, including existing calls. Subsequent rows are deltas against the first parent. Sequence numbers order rows even across backward committer timestamps. The iterator keeps current lifetimes and references in private worker state and reads committed Git objects. A new iterator replays the interval.

The C collector parses regular `.c` and `.h` files with Tree-sitter. It resolves call expressions under libclang's GNU C11 fallback with the repository root as an include directory. Each regular C source or header with a UTF-8 path serves as a translation unit. Other C paths retain their syntax events and carry a resolver diagnostic. Build-specific flags can produce different bindings. Inspect coverage diagnostics, unresolved or ambiguous uses and the reported contexts before using a reference as a call edge. File changes for all languages carry Git object IDs and both sides' zero-based, half-open line ranges. Read an anchor's half-open byte range from its original Git blob. Binary and submodule changes have null line ranges.

For long histories, an optional C++ visitor traverses the same libclang cursors and passes repository-local definitions and calls to Python. On macOS or Linux, set `LLVM_INCLUDE` to an include directory containing `clang-c/Index.h` and run the following from the checkout. The visitor uses the libclang instance loaded by the Python binding.

```sh
mkdir -p "$HOME/.cache/stylebench"
export STYLEBENCH_CLANG_CURSORS="$HOME/.cache/stylebench/clang-cursors.so"
c++ -std=c++17 -O3 -shared -fPIC -I"$LLVM_INCLUDE" stylebench/archive/cursors.cpp -o "$STYLEBENCH_CLANG_CURSORS"
```

Apply each commit atomically. A revision ends one version and starts its successor. A relocation refreshes its source anchor, including when only the blob ID changed. Tracking loss is a censoring event. Initialize from the baseline, then index definition events by lineage and reference additions/removals by source anchor. Git trees provide path-to-blob lookup at any recorded revision.
