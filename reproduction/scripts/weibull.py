"""RQ1 survival distributions on the frozen FFmpeg training population."""

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from matplotlib.ticker import StrMethodFormatter

import plot_style as style
from paper_figure import DATA, OUT, TEXT_PT, paper_size


def survival_panel(ax, duration, event, xlabel, limit, dot_interval):
    """Fit the censored discrete Weibull likelihood and draw the observed survival curve."""
    counts = np.bincount(duration)
    deaths = np.bincount(duration[event], minlength=len(counts))
    # Revisions at elapsed count k have mass S(k) - S(k+1). Censors contribute S(k).
    risk = counts[::-1].cumsum()[::-1] - counts + deaths
    hazard = np.divide(
        deaths, risk, out=np.zeros_like(risk, dtype=float), where=risk > 0
    )
    empirical = np.r_[1.0, (1 - hazard).cumprod()]
    rate = np.log1p(event.sum() / duration.sum())

    def negative_log_likelihood(params):
        scale, shape = np.exp(params)
        h = (np.arange(len(counts) + 1) / scale) ** shape
        return counts @ h[:-1] - deaths @ np.log(-np.expm1(-np.diff(h)))

    fit = minimize(
        negative_log_likelihood,
        [np.log(1 / rate), 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-8},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    scale, shape = np.exp(fit.x)
    exponential_nats = -negative_log_likelihood([np.log(1 / rate), 0.0]) / len(event)
    weibull_nats = -fit.fun / len(event)
    assert weibull_nats >= exponential_nats - 1e-10
    t = np.arange(0, limit + 1, dot_interval)
    ax.plot(
        t,
        empirical[t],
        linestyle="none",
        marker="o",
        markersize=2,
        color=style.PURPLE,
        label="Empirical",
        zorder=3,
    )
    x = np.linspace(0, limit, 1200)
    ax.plot(
        x,
        np.exp(-((x / scale) ** shape)),
        color=style.GREEN,
        label="Weibull fit",
        linewidth=1.1,
    )
    ax.set_xlim(0, limit)
    ax.set_ylim(0, 1.025)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    style.style_line_axes(
        ax,
        xlabel=xlabel,
        ylabel=r"$P(\mathrm{unchanged})$"
        if ax.get_subplotspec().is_first_col()
        else "",
    )
    ax.tick_params(labelsize=TEXT_PT)
    ax.xaxis.label.set_size(TEXT_PT)
    ax.yaxis.label.set_size(TEXT_PT)
    ax.xaxis.labelpad = style.LABELPAD + 4
    ax.yaxis.labelpad = style.LABELPAD + 4
    median = int(np.flatnonzero(empirical <= 0.5)[0])
    return dict(
        shape=shape,
        scale=scale,
        rate=rate,
        log_score_exponential=exponential_nats,
        log_score_weibull=weibull_nats,
        empirical_median=median,
        empirical_at_10=empirical[10],
        exponential_at_10=np.exp(-rate * 10),
        weibull_at_10=np.exp(-((10 / scale) ** shape)),
    )


if __name__ == "__main__":
    with np.load(DATA / "training.npz") as archive:
        data = dict(archive)
    summary = {}
    event = data["revised"].astype(bool)
    assert len(event) == 18193 and event.sum() == 12112
    fig, axes = plt.subplots(
        1, 2, figsize=paper_size(2.0), layout="constrained", sharey=True
    )
    for ax, (key, label, limit, dot_interval) in zip(
        axes,
        (
            ("days", "Elapsed (days)", 1000, 25),
            ("callers", "Referents (commits)", 40, 1),
        ),
        strict=True,
    ):
        summary[key] = survival_panel(ax, data[key], event, label, limit, dot_interval)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=TEXT_PT,
        **style.LEGEND_KW,
    )
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"rq1-training-survival.{extension}", dpi=320)
    plt.close(fig)
    (OUT / "weibull.json").write_text(json.dumps(summary, indent=2) + "\n")
