# Where the inputs came from

The CPU reproduction starts from measured code features and year-end observations in `../data/refit/`. This directory contains the upstream Git replay, context construction and optional GPU encoder. It is independent of the human votes. The pinned first-parent start and tip of every shard are in [trajectories.json](trajectories.json). A segment is one Git trajectory, including its own baseline snapshot. Different segments may revisit the same upstream commits.

From the repository root, this example generates the source packets for The Silver Searcher. It needs Git, a C compiler/libclang compatible with the pinned Python binding, and the locked project environment.

```sh
uv sync --locked
git clone --mirror https://github.com/ggreer/the_silver_searcher.git ag.git
uv run --locked python reproduction/preprocess/replay.py ggreer--the_silver_searcher ag.git ag-replay
```

1. `mine.py` replays the original Git objects using `stylebench.archive`. It records definition edits and resolved reference changes in commit order. `compact.py` emits births, ends and caller-changing commits. Several callers changing in one commit advance the clock once. An edit to the target ends the prior version. A lost match supplies a censored observation.
2. `episodes.py` joins shard boundaries and tracks the previous completed versions of the same function. `native_inputs.py` reads blobs at entry and constructs metadata and code packets. The context contains location, commit subject, earlier edit subjects, removed and added lines, nearby caller snippets, callee signatures and the current function. `ag-replay/inputs/texts.jsonl.gz` contains the exact strings.
3. The paper used the last non-padding hidden state of frozen Qwen3-Embedding-0.6B with a 640-token limit, bfloat16 inference and a float16 embedding cache. The optional encoder requires an NVIDIA GPU with bfloat16 support. To re-encode on such a machine, run these commands from the repository root. Download the pinned model once.

```sh
uv sync --locked --extra backtest
uv run --locked --extra backtest python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', local_dir='qwen-study')"
uv run --locked --extra backtest python reproduction/preprocess/native_embedding.py qwen-study ag-replay ag-embeddings.sqlite
uv run --locked --extra backtest python reproduction/preprocess/features.py ggreer--the_silver_searcher ag-replay ag-features
```

`features.py` normalizes the 1,024 embedding coordinates, prepends 101 metadata coordinates, and selects original entry indices from `history.npz`. GPU kernels and encoder versions can introduce small numerical differences. The lossless feature shards in the submission preserve the original run. To compare regenerated features, load the `features` array from corresponding NPZ files before replacing an input. The standard reproduction verifies the frozen checksums.

The annual training files already encode year-end censoring. Each training observation identifies the entry, its count at the cutoff, and whether a revision was observed by then. For an independent reconstruction, replay each trajectory through the relevant cutoff using `episodes.py --through YEAR --whole-project` and join entries on segment, birth sequence and source token. Start the caller clock at three observed caller changes, keep entries with at least one caller, and retain still-tracked versions as censored. The day clock starts at the timestamp of the third caller change and measures whole elapsed days, floored at zero for backdated commits. Development folds hold out entire files. The evaluation ledger contains only observed, unequal lifetimes of versions of the same function.

To recreate the file of counts and event indicators for the example above, run the following. The expected output is 129 training versions and 96 observed revisions. The version indices here refer to the original replay. The compact refit preserves those indices in `data/refit/ggreer--the_silver_searcher/history.npz:index`.

```sh
uv run --locked python reproduction/preprocess/training_rows.py ag-replay 2013 ag-2013
```

For the two FFmpeg clocks, [calendar_labels.py](calendar_labels.py) recovers the third caller change and end timestamp for each version from the compact event stream. It also recovers the calendar durations known for its predecessors at entry. For a replay and its 2013 year-end labels, run:

```sh
uv run --locked --with-requirements reproduction/requirements.txt python reproduction/preprocess/calendar_labels.py ag-replay ag-2013/training.npz ag-days.npz
```
