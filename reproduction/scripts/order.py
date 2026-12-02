"""Evaluate frozen same-function rankings and render aggregate and per-repository comparisons."""

import csv
import matplotlib.pyplot as plt
import numpy as np

import plot_style as style
from paper_figure import PREDICTIONS, OUT, TEXT_PT, TEXT_WIDTH_IN, paper_size

NAMES = {
    "FFmpeg": "FFmpeg",
    "liballeg/allegro5": "Allegro",
    "zsh-users/zsh": "zsh",
    "nmathewson/libevent_obsolete": "libevent",
    "ggreer/the_silver_searcher": "Silver Searcher",
    "synthetos/TinyG": "TinyG",
    "jqlang/jq": "jq",
    "openresty/luajit2": "LuaJIT",
}
LABELS = ["Random", "Code", "History\nonly", "History\n+ Code"]
COLORS = [style.GRAY, style.BLUE, style.ORANGE, style.GREEN]
METRICS = [r"Accuracy (%) $\uparrow$", r"NLL (nats/pair) $\downarrow$"]


def save(fig, name, dpi=150):
    """Write paper-ready vector and inline raster versions."""
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"claim4-{name}.{suffix}", dpi=dpi)
    plt.close(fig)


def file_scores(checkpoint):
    """Score pairs within each file before giving each file equal weight."""
    w, l, files = (checkpoint[k] for k in ("winner", "loser", "path"))
    utility = [
        checkpoint[k]
        for k in checkpoint
        if k not in ("index", "winner", "loser", "path")
    ]
    _, group, sizes = np.unique(files, return_inverse=True, return_counts=True)
    values = []
    for margins in [np.zeros(len(w)), *[u[w] - u[l] for u in utility]]:
        acc = 100 * ((margins > 0) + 0.5 * (margins == 0))
        nll = np.logaddexp(0.0, -margins)
        values.append([np.bincount(group, weights=y) / sizes for y in (acc, nll)])
    values = np.array(values).transpose(2, 0, 1)
    return values


if __name__ == "__main__":
    model_labels = {
        "standard": "Straight Cox to BT",
        "history": "History only",
        "permanent": "History + code",
        "tuned_standard": "Tuned straight Cox",
        "selected": "Tuned history + code",
        "annual": "Annual refit",
        "recent": "Recent five years",
    }
    rng = np.random.default_rng(31)
    means, draws, detail, table = [], [], {}, []
    for repo, name in NAMES.items():
        with np.load(
            PREDICTIONS / "order" / (repo.replace("/", "--") + ".npz")
        ) as checkpoint:
            by_file = file_scores(checkpoint)
            arms = [
                "Random",
                *[model_labels[k] for k in checkpoint if k in model_labels],
            ]
            pairs = len(checkpoint["winner"])
        means.append(by_file.mean(0)[:4])
        draws.append(
            by_file[rng.integers(len(by_file), size=(2000, len(by_file)))].mean(1)[
                :, :4
            ]
        )
        sample = np.random.default_rng(31).integers(
            len(by_file), size=(2000, len(by_file))
        )
        low, high = np.quantile(by_file[sample].mean(1), [0.025, 0.975], axis=0)
        detail[name] = (
            dict(zip(arms, np.stack([by_file.mean(0), low, high], axis=2))),
            pairs,
            len(by_file),
        )
        for arm, row in zip(arms, by_file.mean(0), strict=True):
            table.append((repo, arm, pairs, len(by_file), *row))

    mean = np.mean(means, axis=0)
    lower, upper = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    width = 0.49 * TEXT_WIDTH_IN  # Each image occupies 49% of the report text block.
    # The ylabel is rotated 90 degrees. Right and left arrows become up and down on the page.
    ylabels = (r"Accuracy (%) $\rightarrow$", r"NLL (nats/pair) $\leftarrow$")
    for j, metric in enumerate(ylabels):
        fig, ax = plt.subplots(figsize=paper_size(2.3, width), layout="constrained")
        x = np.arange(4)
        heights = mean[:, j]
        ax.bar(x, heights, color=COLORS, width=0.72)
        ax.errorbar(
            x,
            heights,
            yerr=np.maximum(0, [heights - lower[:, j], upper[:, j] - heights]),
            fmt="none",
            **style.ERROR_KW,
        )
        top = 100 if j == 0 else 1.05
        for k, value in enumerate(heights):
            ax.text(
                k,
                upper[k, j] + 0.02 * top,
                f"{value:.1f}" if j == 0 else f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=TEXT_PT,
            )
        ax.set_ylim(0, top)
        ax.set_xticks(x, LABELS)
        style.style_line_axes(ax, xlabel="", ylabel=metric)
        ax.yaxis.label.set_size(TEXT_PT)
        ax.yaxis.labelpad = style.LABELPAD + 4
        ax.tick_params(axis="both", which="major", labelsize=TEXT_PT, pad=4)
        ax.xaxis.grid(False)
        save(fig, "accuracy" if j == 0 else "nll", dpi=320)

    for j, metric in enumerate(METRICS):
        fig, axes = plt.subplots(4, 2, figsize=paper_size(6.1), layout="constrained")
        order = [
            "Random",
            "Straight Cox to BT",
            "History only",
            "History + code",
            "Tuned straight Cox",
            "Tuned history + code",
            "Annual refit",
            "Recent five years",
        ]
        palette = dict(
            zip(
                order,
                [*COLORS, style.BLUE, style.GREEN, style.PURPLE, style.RED],
                strict=True,
            )
        )
        for ax, (name, (arms, pairs, files)) in zip(
            axes.flat, detail.items(), strict=True
        ):
            labels = list(arms)
            point, lo, hi = np.array([arms[k][j] for k in labels]).T
            y = np.arange(len(labels))
            ax.barh(y, point, color=[palette[k] for k in labels], height=0.66)
            ax.errorbar(
                point,
                y,
                xerr=np.maximum(0, [point - lo, hi - point]),
                fmt="none",
                **style.ERROR_KW,
            )
            ax.set_yticks(y, labels)
            ax.invert_yaxis()
            ax.set_xlim(0, 103 if j == 0 else 2.25)
            ax.axvline(
                50 if j == 0 else np.log(2),
                color=style.GRAY,
                linestyle=":",
                linewidth=1,
            )
            style.style_line_axes(
                ax,
                xlabel=metric if ax.get_subplotspec().is_last_row() else "",
                ylabel="",
            )
            ax.yaxis.grid(False)
            ax.tick_params(labelsize=TEXT_PT)
            ax.xaxis.label.set_size(TEXT_PT)
            ax.set_title(f"{name}\n({pairs:,} pairs, {files} files)", fontsize=TEXT_PT)
        save(fig, "repositories-accuracy" if j == 0 else "repositories-nll")

    for arm, row in zip(
        ["Random", *list(model_labels.values())[:3]], mean, strict=True
    ):
        table.append(
            (
                "Aggregate",
                arm,
                sum(v[1] for v in detail.values()),
                sum(v[2] for v in detail.values()),
                *row,
            )
        )
    with (OUT / "order.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("repository", "method", "pairs", "files", "accuracy_percent", "nll")
        )
        writer.writerows(table)
