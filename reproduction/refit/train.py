"""Refit every plotted model against its original training data and emit prediction checkpoints."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from cohort import Cohort
from hazards import HazardFit
from select_recipe import select

DATA = ROOT / "data"


def save_order(name, block, predictions, output):
    """Join predictions to the held-out ledger after fitting, and retain original outcome indices."""
    with np.load(DATA / "order" / f"{name}.npz") as z:
        checkpoint = {k: z[k] for k in ("index", "winner", "loser", "path")}
        rows = np.searchsorted(block.index, checkpoint["index"])
        np.testing.assert_array_equal(block.index[rows], checkpoint["index"])
        for arm, utility in predictions.items():
            checkpoint[arm] = utility[rows]
            # Continuous risks can differ slightly between BLAS/SciPy versions.
            np.testing.assert_allclose(
                checkpoint[arm], z[arm], rtol=2e-4, atol=2e-4, err_msg=f"{name}/{arm}"
            )
        if set(checkpoint) != set(z.files):
            raise ValueError(
                f"Missing fitted arm for {name}: {set(z.files) - set(checkpoint)}"
            )
    np.savez_compressed(output / "order" / f"{name}.npz", **checkpoint)


def fit_order(name, blocks, target, output):
    """Fit the fixed recipe and the historical tuning or annual refits reported for this repository."""
    years = sorted(int(p.stem[-4:]) for p in target.directory.glob("train-*.npz"))
    start = years[0]
    labels = [b.labels(f"train-{start}.npz") for b in blocks]
    penalty = 0.1 if name == "FFmpeg" else 1.0
    fit = HazardFit(blocks, labels, start, penalty)
    eta, direct, pooled = fit.forecast(target)
    predictions = dict(
        standard=-eta, history=target.issue(pooled), permanent=target.issue(direct)
    )
    if name != "FFmpeg":
        rep, ridge, mix = select(target, labels[0], start)
        tuned = HazardFit(
            blocks, labels, start, ridge, 101 if rep == "metadata" else 1125
        )
        risk, prob, _ = tuned.forecast(target)
        predictions.update(
            tuned_standard=-risk if mix else -eta,
            selected=target.issue((1 - mix) * pooled + mix * prob),
        )
        print(f"{name} selected {rep}, ridge={ridge}, model weight={mix}", flush=True)
    if len(years) > 1:
        cuts = np.clip(target.year[target.now] - 1, start, 2021)
        for arm, prefix in (
            [("annual", "train"), ("recent", "recent")]
            if name == "FFmpeg"
            else [("annual", "train")]
        ):
            probabilities = direct.copy()
            for year in years[1:]:
                subset = cuts == year
                if not subset.any():
                    continue
                yearly = HazardFit(
                    blocks,
                    [b.labels(f"{prefix}-{year}.npz") for b in blocks],
                    year,
                    penalty,
                )
                probabilities[subset] = yearly.forecast(target)[1][subset]
            predictions[arm] = target.issue(probabilities)
    save_order(name, target, predictions, output)
    return fit, eta


def fit_calendar(blocks, output, commit_fit, commit_risk):
    """Refit elapsed-day baseline, source risk, and history correction on the same FFmpeg versions."""
    labels = []
    for block in blocks:
        with np.load(block.directory / "days.npz") as z:
            train = z["train"]
            labels.append(
                (
                    z["ids"][train],
                    z["days"][train] + 3,
                    z["revised"][train].astype(bool),
                )
            )
    calendar = HazardFit(blocks, labels, 2013, 0.1, calendar=True)
    target = blocks[-1]
    raw, hist = calendar.context(target, calendar=True)
    with np.load(DATA / "calibration.npz") as z:
        rows = dict(z)
    ids = np.searchsorted(target.index, rows["index"])
    np.testing.assert_array_equal(target.index[ids], rows["index"])
    for prefix, fit, risk in (
        ("day", calendar, raw + calendar.correction(hist)),
        ("commit", commit_fit, commit_risk),
    ):
        for field, value in (
            ("risk", risk[ids]),
            ("curve", fit.calibrated.cumulative),
            ("tail", fit.calibrated.tail),
        ):
            key = prefix + "_" + field
            np.testing.assert_allclose(
                value, rows[key], atol=2e-4, rtol=2e-4, err_msg=key
            )
            rows[key] = value
    np.savez_compressed(output / "calibration.npz", **rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--repo", help="Refit one repository, e.g. jqlang--jq or FFmpeg"
    )
    args = parser.parse_args()
    (args.output / "order").mkdir(parents=True, exist_ok=True)
    for ledger in sorted((DATA / "order").glob("*.npz")):
        name = ledger.stem
        if args.repo and name != args.repo:
            continue
        start = time.perf_counter()
        print(f"Refitting {name} ...", flush=True)
        folders = (
            ["FFmpeg-branch-native", "FFmpeg-main-replication"]
            if name == "FFmpeg"
            else [name]
        )
        blocks = [Cohort(DATA / "refit" / f) for f in folders]
        fit, eta = fit_order(name, blocks, blocks[-1], args.output)
        if name == "FFmpeg":
            fit_calendar(blocks, args.output, fit, eta)
        print(
            f"Verified {name} in {time.perf_counter() - start:.1f} seconds.", flush=True
        )
    if args.repo and not (DATA / "order" / (args.repo + ".npz")).exists():
        parser.error(f"Unknown repository {args.repo}")
