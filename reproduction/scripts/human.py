"""Search interpretable facets of the frozen human preference versus observed lifetime plot."""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from plot_style import BLUE, style_line_axes
from paper_figure import TEXT_PT, TEXT_WIDTH_IN, paper_size


from preferences import fit_utilities
from paper_figure import DATA, OUT

out = OUT
study = "Dec012026-observed_lifetime_facets"
records = list(csv.DictReader((DATA / "ballots.csv").open()))
reviewers = ("A", "B", "C")
agreement = Counter()
decisive = Counter()
groups = defaultdict(list)
uses = Counter()
commit_functions = defaultdict(set)
for row in records:
    groups[row["repository"], row["path"], row["function"]].append(row)
    uses.update([row["current_id"], row["proposed_id"]])
    commit_functions[row["repository"], row["proposed_revision"]].add(
        (row["path"], row["function"])
    )
    for a, b in combinations([row[r] for r in reviewers], 2):
        agreement[a == b] += 1
        if "skip" not in (a, b):
            decisive[a == b] += 1
pd.DataFrame(
    [
        ("decisive", decisive[True], sum(decisive.values())),
        ("including skips", agreement[True], sum(agreement.values())),
    ],
    columns=["comparison", "agree", "total"],
).to_csv(OUT / "agreement.csv", index=False)
frame = []
for (repo, path, name), rows in groups.items():
    ids = list(dict.fromkeys(r[k] for r in rows for k in ("current_id", "proposed_id")))
    wins = []
    for r in rows:
        left, right = r["current_id"], r["proposed_id"]
        wins.extend(
            (right, left) if r[v] == "yes" else (left, right)
            for v in reviewers
            if r[v] != "skip"
        )
    utilities, _, _ = fit_utilities(ids, wins)
    u = dict(zip(ids, utilities, strict=True))
    for r in rows:
        votes = [r[v] for v in reviewers if r[v] != "skip"]
        if not votes:
            continue
        left, right = r["current_id"], r["proposed_id"]
        x = round(float(u[right] - u[left]), 10)
        y = np.log(int(r["proposed_ticks"]) / int(r["current_ticks"]))
        lines = int(r["current_lines"])
        delta = int(r["proposed_lines"]) - lines
        band = (
            "One decisive"
            if len(votes) == 1
            else ("Agreed" if len(set(votes)) == 1 else "Disagreed")
        )
        frame.append(
            dict(
                key=r["pair_key"],
                repo=repo,
                path=path,
                x=x,
                y=y,
                period=r["split"].title(),
                agreement=band,
                votes=str(len(votes)),
                lines=lines,
                change="Grew"
                if delta > 0
                else "Shrank"
                if delta < 0
                else "Same length",
                graph="Shared version"
                if max(uses[left], uses[right]) > 1
                else "Isolated pair",
                commit="Multiple functions"
                if len(commit_functions[repo, r["proposed_revision"]]) > 1
                else "One function",
                favored="Proposed" if x > 0 else "Current" if x < 0 else "Tied",
            )
        )
df = pd.DataFrame(frame)
assert len(df) == 73
median = df.lines.median()
df["size"] = np.where(df.lines <= median, "Shorter functions", "Longer functions")
file_ids, file_names = pd.factorize(
    pd.MultiIndex.from_frame(df[["repo", "path"]]), sort=True
)
x, y = df.x.to_numpy(), df.y.to_numpy()


def correlation(indices):
    """Rank the two contrasts within a facet, retaining ties at their average rank."""
    a, b = rankdata(x[indices]), rankdata(y[indices])
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


single = [
    "repo",
    "period",
    "agreement",
    "votes",
    "size",
    "change",
    "graph",
    "commit",
    "favored",
]
pairs = list(
    combinations(["size", "change", "period", "agreement", "graph", "commit"], 2)
)
groups = []
cells = {}
scores = []
for facets in [(), *((v,) for v in single), *pairs]:
    partitions = (
        df.groupby(list(facets)).indices
        if facets
        else {"All rated diffs": np.arange(len(df))}
    )
    for values, idx in partitions.items():
        values = values if isinstance(values, tuple) else (values,)
        name = " / ".join(values)
        family = " × ".join(facets) or "all"
        ids = np.unique(file_ids[idx])
        rho = correlation(idx)
        eligible = bool(
            facets
            and len(idx) >= 12
            and len(ids) >= 6
            and min(len(np.unique(x[idx])), len(np.unique(y[idx]))) >= 3
        )
        row = dict(
            facets=family,
            group=name,
            edits=len(idx),
            files=len(ids),
            rho=rho,
            eligible=eligible,
        )
        cells[family, name] = idx
        if eligible:
            leave_one = [correlation(idx[file_ids[idx] != i]) for i in ids]
            row.update(loo_min=np.min(leave_one), loo_max=np.max(leave_one))
            a, b = rankdata(x[idx]), rankdata(y[idx])
            contributions = np.bincount(
                file_ids[idx],
                (a - a.mean()) * (b - b.mean()),
                minlength=len(file_names),
            )
            scores.append(contributions / np.linalg.norm(contributions))
        groups.append(row)
table = pd.DataFrame(groups)
rng = np.random.default_rng(20261201)
score_matrix = np.array(scores)
observed = -score_matrix.sum(axis=1)
flips = rng.choice([-1.0, 1.0], size=(20000, len(file_names)))
max_stats = (-flips @ score_matrix.T).max(axis=1)
table.loc[table.eligible, "search_p"] = [
    (1 + sum(max_stats >= t - 1e-12)) / (1 + len(max_stats)) for t in observed
]
table.to_csv(out / "facets.csv", index=False)
df.to_csv(out / "memberships.csv", index=False)
ordered = table[table.eligible].sort_values("rho")
passed = ordered[(ordered.rho <= -0.5) & (ordered.loo_max < 0)]
winner = (passed if len(passed) else ordered).iloc[0]
winner_key = winner.facets, winner.group
indices = cells[winner_key]
by_repo = [
    list(np.unique(file_ids[g]))
    for g in df.iloc[indices].groupby("repo").groups.values()
]
by_file = {i: indices[file_ids[indices] == i] for i in np.unique(file_ids[indices])}
draws = []
for _ in range(5000):
    sample = np.concatenate(
        [by_file[i] for fs in by_repo for i in rng.choice(fs, len(fs), replace=True)]
    )
    draws.append(correlation(sample))
interval = np.nanquantile(draws, [0.025, 0.975])
summary = dict(
    eligible=len(ordered),
    passes=len(passed),
    total_groups=len(table) - 1,
    strongest=winner.dropna().to_dict(),
    median_lines=median,
    pointwise_interval=interval.tolist(),
    bootstrap_valid=int(np.isfinite(draws).sum()),
    pooled_rho=correlation(np.arange(len(df))),
)
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

# Inspect every repository, including those below the registered support floor.
repo_diagnostics = []
for name, idx in df.groupby("repo").indices.items():
    ids = np.unique(file_ids[idx])
    leave_one = [correlation(idx[file_ids[idx] != i]) for i in ids]
    row = dict(
        repository=name,
        edits=len(idx),
        files=len(ids),
        rho=correlation(idx),
        loo_min=np.nanmin(leave_one),
        loo_max=np.nanmax(leave_one),
    )
    for period in ("Dev", "Test"):
        subset = idx[df.period.to_numpy()[idx] == period]
        row[period.lower() + "_n"] = len(subset)
        row[period.lower() + "_rho"] = correlation(subset)
    repo_diagnostics.append(row)
pd.DataFrame(repo_diagnostics).to_csv(out / "repositories.csv", index=False)
# Display the edit-length facet pooled across both original sampling periods.
length_groups = [
    (label, cells["change", label]) for label in ["Grew", "Same length", "Shrank"]
]
repo_titles = {
    "angband/angband": "Angband",
    "curl/curl": "curl",
    "krb5/krb5": "krb5",
    "liballeg/allegro5": "Allegro",
    "nmathewson/libevent_obsolete": "libevent",
    "openzfs/zfs": "OpenZFS",
    "redis/redis": "Redis",
    "zmanda/amanda": "Amanda",
    "zsh-users/zsh": "zsh",
}
repo_groups = [
    (repo_titles[name], idx) for name, idx in df.groupby("repo").indices.items()
]
# Follow-up requested after the original facet search. Use crawl-time stars from the fixed panel.
panel = pd.read_csv(DATA / "panel.csv")
star_counts = panel.set_index("repository").stars
assert star_counts.index.is_unique
stars = df.repo.map(star_counts)
assert stars.notna().all() and (stars >= 100).all()
bands = pd.cut(
    stars,
    [100, 1000, 10000, np.inf],
    right=False,
    labels=["100–999", "1,000–9,999", "10,000+"],
)
star_groups = []
star_summary = []
star_omissions = []
star_rng = np.random.default_rng(20261201)
for band, idx in df.groupby(bands, observed=True).indices.items():
    star_groups.append((band + " stars", idx))
    band_repos = df.repo.iloc[idx]
    file_groups = []
    for repo in sorted(band_repos.unique()):
        repo_idx = idx[(band_repos == repo).to_numpy()]
        file_groups.append(
            [repo_idx[file_ids[repo_idx] == k] for k in np.unique(file_ids[repo_idx])]
        )
        remainder = idx[(band_repos != repo).to_numpy()]
        star_omissions.append(
            dict(
                band=band,
                omitted=repo,
                edits=len(remainder),
                rho=correlation(remainder),
            )
        )
    bootstrap = []
    for _ in range(5000):
        draw = np.concatenate(
            [
                fs[i]
                for fs in file_groups
                for i in star_rng.integers(len(fs), size=len(fs))
            ]
        )
        bootstrap.append(correlation(draw))
    lo, hi = np.nanquantile(bootstrap, [0.025, 0.975])
    star_summary.append(
        dict(
            band=band,
            repositories=band_repos.nunique(),
            edits=len(idx),
            files=len(np.unique(file_ids[idx])),
            rho=correlation(idx),
            lower=lo,
            upper=hi,
        )
    )
assert sum(r["edits"] for r in star_summary) == len(df)
pd.DataFrame(star_summary).to_csv(out / "star-bands.csv", index=False)
pd.DataFrame(star_omissions).to_csv(
    out / "star-bands-leave-one-repo-out.csv", index=False
)
displayed = []
for suffix, plot_groups, ncols in [
    ("", length_groups, 3),
    ("-repositories", repo_groups, 3),
    ("-stars", star_groups, 3),
]:
    nrows = (len(plot_groups) + ncols - 1) // ncols
    # Lay out panels at the available paper width, then add room for text.
    width_pt = 72 * TEXT_WIDTH_IN
    left, right, top, bottom = 40, 6, 5, 35
    col_gap, row_gap = 13, 9
    panel_width = (width_pt - left - right - (ncols - 1) * col_gap) / ncols
    panel_height = 0.82 * panel_width
    height_pt = top + nrows * panel_height + (nrows - 1) * row_gap + bottom
    fig, axs = plt.subplots(
        nrows,
        ncols,
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=paper_size(height_pt / 72),
    )
    fig.subplots_adjust(
        left=left / width_pt,
        right=1 - right / width_pt,
        top=1 - top / height_pt,
        bottom=bottom / height_pt,
        wspace=col_gap / panel_width,
        hspace=row_gap / panel_height,
    )
    for ax, (label, idx) in zip(axs.flat, plot_groups):
        style_line_axes(ax, xlabel="", ylabel="")
        ax.tick_params(labelsize=TEXT_PT)
        coords, counts = np.unique(
            np.round(np.column_stack((x[idx], y[idx])), 10), axis=0, return_counts=True
        )
        ax.scatter(
            *coords.T,
            s=16 * counts,
            color=BLUE,
            edgecolor="white",
            linewidth=0.25,
            alpha=0.7,
            zorder=3,
        )
        ax.axhline(0, color="0.65", lw=0.45)
        ax.axvline(0, color="0.65", lw=0.45)
        if len(np.unique(x[idx])) > 1:
            xx = np.array([min(x[idx]), max(x[idx])])
            ax.plot(
                xx,
                np.polyval(np.polyfit(x[idx], y[idx], 1), xx),
                color="0.65",
                linewidth=0.8,
            )
        rho = correlation(idx)
        stats = rf"$n={len(idx)}$"
        p = np.nan
        if np.isfinite(rho):
            # The study's rank-score sign flip, two-sided within this panel.
            a, b = rankdata(x[idx]), rankdata(y[idx])
            files, inverse = np.unique(file_ids[idx], return_inverse=True)
            scores_by_file = np.bincount(
                inverse, weights=(a - a.mean()) * (b - b.mean())
            )
            exact = len(files) <= 14
            signs = (
                np.array(list(product((-1, 1), repeat=len(files))))
                if exact
                else flips[:, files]
            )
            extreme = np.count_nonzero(
                abs(signs @ scores_by_file) >= abs(scores_by_file.sum()) - 1e-12
            )
            p = extreme / len(signs) if exact else (1 + extreme) / (1 + len(signs))
            significance = "*" * sum(p < threshold for threshold in (0.05, 0.01, 0.001))
            if significance:
                ax.text(
                    0.95,
                    0.95,
                    rf"$\mathbf{{{significance}}}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=TEXT_PT,
                    color="black",
                )
            stats += rf", $\rho={rho:.2f}$"
        displayed.append(
            dict(
                facet=suffix.lstrip("-") or "length",
                group=label,
                edits=len(idx),
                files=len(np.unique(file_ids[idx])),
                rho=rho,
                file_clustered_p=p,
            )
        )
        ax.text(
            0.04,
            0.95,
            stats,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=TEXT_PT,
        )
        ax.text(
            0.04,
            0.04,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=TEXT_PT,
            color="0.40",
        )
        ax.set_ylim(y.min() - 0.25, y.max() + 1)
    fig.supxlabel("Human Log-Utility Difference", y=2 / height_pt, fontsize=TEXT_PT)
    fig.supylabel("Survival Log-Odds", x=2 / width_pt, fontsize=TEXT_PT)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{study}{suffix}.{ext}", facecolor="white", dpi=300)

pd.DataFrame(displayed).to_csv(OUT / "plotted-correlations.csv", index=False)
