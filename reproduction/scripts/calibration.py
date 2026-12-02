"""Compute held-out file-bootstrap calibration on two clocks and draw the six paper panels."""

import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

import plot_style as style
from paper_figure import PREDICTIONS, OUT, TEXT_PT, paper_size

BANDS = (
    ("three_to_five", 3, 5, "3--5"),
    ("six_to_twelve", 6, 12, "6--12"),
    ("thirteen_plus", 13, np.inf, "13+"),
)


def panel_data(rows, duration, rate, grid, exposure):
    """Resample whole files to quantify uncertainty in forecasts and empirical survival."""
    paths, group, sizes = np.unique(
        rows["path"], return_inverse=True, return_counts=True
    )
    weights = np.random.default_rng(31).multinomial(
        len(paths), np.full(len(paths), 1 / len(paths)), size=2000
    )
    t = duration[:, None]
    revised = rows["revised"][:, None].astype(bool)
    predicted = np.exp(-np.outer(rate, exposure))
    risk = (t > grid) | ((t == grid) & revised)
    failures = (t == grid) & revised
    sums = []
    for values in (predicted, risk, failures):
        totals = np.zeros((len(paths), len(grid)))
        np.add.at(totals, group, values)
        sums.append(totals)
    forecast, at_risk, deaths = sums
    low, high = np.quantile(
        (weights @ forecast) / (weights @ sizes)[:, None], [0.025, 0.975], axis=0
    )
    # A revision at k affects survival at k+1. A version censored at k contributes through k.
    n = weights @ at_risk
    steps = 1 - np.divide(weights @ deaths, n, out=np.zeros_like(n), where=n > 0)
    km_draws = np.column_stack([np.ones(len(n)), np.cumprod(steps[:, :-1], axis=1)])
    n = at_risk.sum(0)
    steps = 1 - np.divide(deaths.sum(0), n, out=np.zeros_like(n), where=n > 0)
    return dict(
        predicted=predicted.mean(0),
        lower=low,
        upper=high,
        empirical=np.r_[1.0, steps[:-1].cumprod()],
        empirical_interval=np.quantile(km_draws, [0.025, 0.975], axis=0),
        support=(at_risk > 0).sum(0),
    )


def draw_panel(ax, grid, marks, dots, values):
    """Draw the forecast interval and fade observations with fewer than ten files."""
    p = values["predicted"]
    low, high = values["lower"], values["upper"]
    ax.fill_between(grid, low, high, color=style.RED, alpha=0.20, linewidth=0)
    ax.plot(grid, p, color=style.RED, lw=1.2)
    marks = np.isin(grid, marks)
    ax.errorbar(
        grid[marks],
        (low[marks] + high[marks]) / 2,
        yerr=(high[marks] - low[marks]) / 2,
        fmt="none",
        ecolor=style.RED,
        elinewidth=0.8,
        capsize=2,
    )
    support = values["support"]
    # Join at the first low-support count and stop when the last file leaves.
    solid = np.arange(len(grid)) <= (
        np.flatnonzero(support < 10)[0] if (support < 10).any() else len(grid)
    )
    for use, opacity in (
        (solid & (support > 0), 1.0),
        ((support < 10) & (support > 0), 0.35),
    ):
        ax.fill_between(
            grid[use],
            *values["empirical_interval"][:, use],
            step="post",
            color=style.PURPLE,
            alpha=0.12 * opacity,
            linewidth=0,
        )
    for use, opacity in ((support >= 10, 1.0), ((support < 10) & (support > 0), 0.35)):
        show = dots & use
        ax.plot(
            grid[show],
            values["empirical"][show],
            linestyle="none",
            marker="o",
            markersize=2.3,
            color=style.PURPLE,
            alpha=opacity,
            zorder=3,
        )


if __name__ == "__main__":
    with np.load(PREDICTIONS / "calibration.npz") as archive:
        rows = dict(archive)
    days, day_risk, day_curve, day_tail = (
        rows[k] for k in ("days", "day_risk", "day_curve", "day_tail")
    )
    commit_risk, commit_curve, commit_tail = (
        rows[k] for k in ("commit_risk", "commit_curve", "commit_tail")
    )
    summary = []
    fig = plt.figure(figsize=paper_size(3.25), layout="constrained")
    arms = (
        (
            "Elapsed (days)",
            days,
            day_risk,
            day_curve,
            day_tail,
            0,
            np.arange(321),
            [0, 60, 120, 180, 240, 300],
            [30, 90, 180, 270],
        ),
        (
            "Referents (commits)",
            rows["count"],
            commit_risk,
            commit_curve,
            commit_tail,
            3,
            np.arange(3, 101),
            [3, 5, 10, 20, 50, 100],
            [4, 8, 13, 23],
        ),
    )
    for panel, (label, duration, eta, curve, tail, origin, grid, ticks, marks) in zip(
        fig.subfigures(2, 1), arms, strict=True
    ):
        count_clock = origin == 3
        dot_counts = (
            np.unique(np.geomspace(grid[0], grid[-1], 42).round())
            if count_clock
            else grid[::10]
        )
        dots = np.isin(grid, dot_counts)
        rate = np.exp(eta.clip(-12, 12))
        t = duration - origin
        h = curve[t.clip(max=len(curve) - 1)] + np.maximum(0, t - len(curve) + 1) * tail
        step = np.diff(curve, append=curve[-1] + tail)[t.clip(max=len(curve) - 1)]
        score = -rate * h + rows["revised"] * np.log(-np.expm1(-rate * step))
        summary.append([label, "all", len(score), score.mean()])
        known = rows["previous_count"] >= 3
        summary.append(
            [
                label,
                "known predecessor (three panels)",
                int(known.sum()),
                score[known].mean(),
            ]
        )
        axes = panel.subplots(1, 3, sharex=True, sharey=True)
        for ax, (key, start, end, title) in zip(axes, BANDS, strict=True):
            use = (rows["previous_count"] >= start) & (rows["previous_count"] <= end)
            data = panel_data(
                {k: rows[k][use] for k in ("path", "revised")},
                duration[use],
                rate[use],
                grid,
                curve[grid - origin],
            )
            if not count_clock:
                ax.set_title(f"Previous lasted\n{title} commits", fontsize=TEXT_PT)
            draw_panel(ax, grid, marks, dots, data)
            style.style_line_axes(
                ax,
                xlabel="",
                ylabel=r"$P(\mathrm{unchanged})$" if ax is axes[0] else "",
            )
            ax.tick_params(axis="both", which="major", labelsize=TEXT_PT)
            ax.yaxis.label.set_size(TEXT_PT)
            ax.yaxis.labelpad = style.LABELPAD + 4
            summary.append([label, key, int(use.sum()), score[use].mean()])
        if count_clock:
            axes[0].set_xscale("symlog", linthresh=8)
        axes[0].set_xticks(ticks, labels=list(map(str, ticks)))
        axes[0].set_xlim(grid[0], 106 if count_clock else 325)
        axes[0].set_yticks(
            [0, 0.25, 0.5, 0.75, 1], labels=["0.00", "0.25", "0.50", "0.75", "1.00"]
        )
        axes[0].set_ylim(0, 1.05)
        axes[1].set_xlabel(label, fontsize=TEXT_PT, labelpad=style.LABELPAD + 4)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=style.PURPLE,
                label="Empirical",
                linestyle="none",
                marker="o",
                markersize=2.3,
            ),
            Line2D([], [], color=style.RED, label="Predicted", lw=1.2),
            Patch(facecolor=style.GRAY, alpha=0.20, label=r"95% interval"),
        ],
        loc="outside lower center",
        ncol=3,
        fontsize=TEXT_PT,
        **style.LEGEND_KW,
    )
    fig.savefig(OUT / "ffmpeg-prior-conditioned-calibration.pdf")
    fig.savefig(OUT / "ffmpeg-prior-conditioned-calibration.png", dpi=330)
    plt.close(fig)
    with (OUT / "calibration.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("clock", "previous_lifetime", "versions", "mean_log_score"))
        writer.writerows(summary)
