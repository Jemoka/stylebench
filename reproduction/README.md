# Reproduce the Stylebench paper

The full run fits the models on their historical training splits, predicts held-out lifetimes and pair winners, fits human utilities from the ballots, and generates all nine figures and both tables. On the published comparison it gives **72.49% accuracy and 0.635 NLL** for History + Code across 3,530 pairs. The numerical inputs are bundled in this directory. A grader can run the study on a CPU with no model download, account, API key, or access to the authors’ machines.

## Run from a fresh checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Run the following from a terminal on macOS or Linux.

```sh
git clone https://github.com/Jemoka/stylebench.git
cd stylebench
uv sync --locked
uv run --locked --with-requirements reproduction/requirements.txt python reproduction/run.py --refit
```

The root Python version file selects Python 3.14. The project packages and build environment are locked in [uv.lock](../uv.lock). The scientific and rendering dependencies, including transitive dependencies, are pinned in [requirements.txt](requirements.txt). Plotting uses bundled Matplotlib fonts and runs headlessly. The initial environment setup needs network access.

Allow **2–5 minutes**, **8 GB available RAM** and **1 GB free disk** for the CPU run and environment. A clean laptop checkout completed the full run in 97 seconds (5.4 GB peak resident memory). A faster check from saved per-version forecasts takes about ten seconds. It still fits the two Weibull curves and human utilities, scores all held-out pairs, and computes the uncertainty intervals.

```sh
uv run --locked --with-requirements reproduction/requirements.txt python reproduction/run.py
```

Open `reproduction/results/` to see the PNG and PDF figures, CSV tables and numerical summaries. Use `--output /path/to/results` for another directory. Each invocation checks the input SHA-256 digests, and finishes by checking the numerical results and output files. The full run also compares refitted risks, curves and utilities against their published checkpoints, then feeds the **newly fitted predictions** to the figures. Its tolerance for continuous predictions is `atol=2e-4, rtol=2e-4`; the headline accuracy check allows 0.002 percentage points.

## Paper outputs

| Paper result | Script in `scripts/` | Output in `results/` |
| --- | --- | --- |
| FFmpeg training survival on two clocks | `weibull.py` | `rq1-training-survival.pdf`, `weibull.json` |
| Held-out survival by previous lifetime | `calibration.py` | `ffmpeg-prior-conditioned-calibration.pdf`, `calibration.csv` |
| Aggregate order accuracy and negative log-likelihood | `order.py` | `claim4-accuracy.pdf`, `claim4-nll.pdf`, `order.csv` |
| Appendix order results by repository, including tuned and annual fits | `order.py` | `claim4-repositories-accuracy.pdf`, `claim4-repositories-nll.pdf` |
| Reviewer agreement table | `human.py`, `preferences.py` | `agreement.csv` |
| Human comparisons by edit length, stars and repository | `human.py` | `Dec012026-observed_lifetime_facets{,-stars,-repositories}.pdf`, `plotted-correlations.csv` |
| Appendix repository roster | `run.py` | `repositories-table.csv` |

## What is counted

* The FFmpeg training sample contains **18,193 function versions**, including 12,112 observed revisions. Training observations end in 2013. The held-out mainline evaluation covers 2014–2022. Each clock starts at the third caller-changing commit. The two Weibull shapes are 0.555 for elapsed days and 0.557 for caller changes.
* The three calibration panels include **5,673 versions with a known predecessor**. The corresponding mean NLLs are **5.212 per version** on days and **2.198** on caller changes. Using all 9,683 held-out versions gives **4.837** and **1.924**. These scores are for probability mass on different discrete time units.
* The ranking comparison uses **eight measurable codebases**, with a separate fit in each. The 15-repository star-stratified roster defines the study panel. The reported ranking analysis used FFmpeg and the seven transfer repositories with comparable archived results. Accuracy is averaged within file, then within repository, then across repositories; a tied score receives half credit. The aggregate includes 309 repository/file groups. NLL is the negative natural logarithm of the probability assigned to the actual winner.
* Three reviewers voted on **79 diffs** from nine repositories across the pooled dev and test samples. At least one reviewer chose a side on 73 diffs. Agreement is **74/108** among reviewer pairs who both chose a side and **113/237** including skips. The overall Spearman correlation is **−0.068**. In the middle star band it is **−0.324** across 37 diffs. The vertical coordinate in these figures is the natural log of the observed lifetime ratio, newer over older. File-clustered two-sided tests give the panel stars; the subgroup results are exploratory.

These counts specify the data actually scored where the manuscript uses shorthand, including “commits” for training versions, an earlier calendar range in the calibration caption, and 75 planned human comparisons.

## Model and data layout

* [data/](data/) contains version-level durations, frozen forecast ledgers, de-identified ballots, the panel roster, frozen human-study [splits](data/splits/), and the numerical [refit inputs](data/refit/). See the [data dictionary](data/README.md).
* [preprocess/](preprocess/README.md) contains the original Git-to-events replay, packet construction, and optional Qwen encoding. The course reproduction starts after the frozen embedding step. The [CodeReference dataset](https://huggingface.co/datasets/jemoka/codereference) and [Qwen encoder](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) are the upstream public resources.
* [refit/](refit/) estimates the population revision hazard, fits code risk, then fits a history correction with code risk as an offset. A second hazard estimates tracking loss. It computes the probability of outlasting each already-observed predecessor and places the new version among their fixed scores. The regularized hazard likelihood and observation model live in [stylebench/analysis](../stylebench/analysis/).
* [scripts/](scripts/) scores pairs, refits the Gaussian-prior Bradley–Terry model for reviewer votes and draws the figures. The **Code** or straight Cox comparator uses the negative fitted log hazard as a utility. **History only** uses empirical probabilities from prior training lifetimes and the known predecessor count. **History + Code** uses the history-conditioned probability and score placement. Random assigns 0.5 to each winner.
* The bootstrap seed is 31; the human subgroup resampling and sign-flip seed is 20261201. The five development folds hold out files. The full run recomputes their 24-way selection on earlier data and the expanding/trailing annual models before scoring the later outcomes. The fits use deterministic optimization.

For a smaller example that retrains and verifies a single repository, run:

```sh
uv run --locked --with-requirements reproduction/requirements.txt python reproduction/refit/train.py reproduction/results/refitted --repo jqlang--jq
```

The library under `stylebench/` has no dependency on this submission directory.
