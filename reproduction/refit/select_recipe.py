"""Select the representation, ridge penalty and history mixture on earlier files."""

from itertools import product
import numpy as np

from hazards import HazardFit


def select(block, labels, cut):
    """Choose among 24 recipes by file-equal out-of-fold accuracy, then log score."""
    with np.load(block.directory / "folds.npz") as z:
        fold, w, l, paths = (z[k] for k in ("fold", "winner", "loser", "path"))
    configs = list(
        product(("metadata", "embedding"), (0.1, 1.0, 10.0), (0.0, 0.25, 0.5, 1.0))
    )
    margins = {key: np.full(len(w), np.nan) for key in configs}
    for f in range(5):
        train = fold[labels[0]] != f
        validation = fold[w] == f
        for representation, penalty in dict.fromkeys((s, p) for s, p, _ in configs):
            fit = HazardFit(
                [block],
                [tuple(a[train] for a in labels)],
                cut,
                penalty,
                101 if representation == "metadata" else 1125,
            )
            _, model, pooled = fit.forecast(block, cut)
            for mix in (0.0, 0.25, 0.5, 1.0):
                u = block.issue((1 - mix) * pooled + mix * model)
                margins[representation, penalty, mix][validation] = (
                    u[w[validation]] - u[l[validation]]
                )
    _, group, n = np.unique(paths, return_inverse=True, return_counts=True)
    scores = {}
    for key, m in margins.items():
        if not np.isfinite(m).all():
            raise ValueError("Missing out-of-fold predictions")
        accuracy = (m > 0) + 0.5 * (m == 0)
        scores[key] = tuple(
            (np.bincount(group, weights=y) / n).mean()
            for y in (accuracy, -np.logaddexp(0, -m))
        )
    return max(scores, key=lambda k: (*scores[k], -k[2], k[1], k[0] == "metadata"))
