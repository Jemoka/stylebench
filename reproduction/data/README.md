# Data dictionary

All array files use NumPy NPZ and load with `allow_pickle=False`. The source and outcome ledgers use the original integer version IDs. The compact matrices preserve every training row, each evaluated entry and the transitive closure of earlier entries needed to issue their scores. Model fitting uses year-specific training labels only. Scoring joins the observed winners after fitting.

| File | Unit and fields |
| --- | --- |
| `training.npz` | One FFmpeg training version. `days` and `callers` count elapsed time from the third caller change; `revised=False` indicates right censoring. |
| `calibration.npz` | Mainline test version ID, file, previous count, observed count, days and revision indicator. `*_risk` are fitted log hazard multipliers. `*_curve` and `*_tail` are cumulative baseline hazards and extrapolation increments. |
| `order/<repo>.npz` | Original IDs in `index`; `winner` and `loser` index rows of the utility vectors. `path` supplies the per-pair file cluster. Each arm has a separate utility vector. |
| `refit/<trajectory>/features-*.npz` | Float32 entry matrix, 101 metadata plus 1,024 normalized Qwen coordinates. Shards are ordered by their first compact row. |
| `refit/<trajectory>/history.npz` | Original IDs in `index`, entry timestamps in UTC seconds, effective calendar years, and ragged history. For row i, slice `older` and `counts` between `offsets[i]` and `offsets[i+1]` to read its predecessors and their already-observed counts. |
| `train-YYYY.npz`, `recent-YYYY.npz` | Compact row IDs, caller-change counts starting at three, and boolean revision indicators observed by that year-end. Recent fits use births in the trailing five years. |
| `days.npz`, `folds.npz` | FFmpeg calendar observations, aligned earlier durations and training mask; transfer-repository file folds, earlier comparable pairs and their paths. |
| `ballots.csv` | One diff. A, B and C are anonymous reviewers. Yes favors the proposed version; no favors the current version; skip is retained in three-choice agreement. Version IDs join comparisons within the same function. |
| `panel.csv`, `splits/*.json` | Crawl-time stars, first-parent history through 2022, pinned tips and study-year cutoffs. Candidate diffs for the nine available Hub repositories are indexed under `candidates/`. The JSONs identify dataset revisions and row intervals when a repository was available on the Hub, and Git commits otherwise. |

Git trajectories and exact shard endpoints are in [the preprocessing manifest](../preprocess/trajectories.json). The repository panel and ranking benchmark are distinct populations. Neither the random comparator nor the human correlation plots use language-model judge votes.
