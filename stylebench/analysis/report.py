"""Score the preregistered comparison on matched held-out function versions."""

import argparse
import json
from pathlib import Path

import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    arms = ("common", "metadata", "embedding")
    data = {arm: json.loads((args.results / f"{arm}.json").read_text()) for arm in arms}
    rows = data["common"]["test"]
    fields = ("path", "start", "byte", "end", "ticks")
    identities = [tuple(row[key] for key in fields) for row in rows]
    for arm, result in data.items():
        if (result["arm"] != arm or result["windows"] != config["windows"]
                or [tuple(row[key] for key in fields) for row in result["test"]] != identities):
            raise ValueError("Held-out rows or annual windows differ across arms")
    if len(set(identities)) != len(rows) or not rows:
        raise ValueError("Expected unique held-out versions")
    chosen = max(arms[1:], key=lambda arm: max(data[arm]["validation"].values()))
    scores = {arm: np.array([row["log_score"] for row in data[arm]["test"]]) for arm in arms}
    gains = scores[chosen] - scores["common"]
    paths, clusters = np.unique([row["path"] for row in rows], return_inverse=True)
    counts = np.bincount(clusters)
    sums = np.bincount(clusters, weights=gains)
    rng = np.random.default_rng(config["seed"])
    draws = []
    for _ in range(config["bootstrap"]):
        sample = rng.integers(len(paths), size=len(paths))
        draws.append(sums[sample].sum() / counts[sample].sum())
    summary = dict(selected=chosen, versions=len(rows), files=len(paths),
                   endpoints=sum(row["end"] is not None for row in rows),
                   mean_log_score={arm: float(values.mean()) for arm, values in scores.items()},
                   gain=float(gains.mean()), file_bootstrap_95=np.quantile(draws, [.025, .975]).tolist(),
                   embedding_increment=float((scores["embedding"] - scores["metadata"]).mean()),
                   decision="win" if gains.mean() > 0 else "loss")
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
