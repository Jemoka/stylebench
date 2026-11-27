"""Freeze model coefficients and training provenance before opening the held-out cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stylebench.analysis.cohort import Cohort
from stylebench.analysis.design import design, embeddings
from stylebench.analysis.hazard import Hazard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sizing", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    gate = json.loads(args.sizing.read_text())
    if not gate["passed"]:
        raise ValueError("Training precision or sample size is insufficient")
    years = gate["years"]
    c = Cohort(args.output / "cohorts", years, cfg)
    train = c.informative
    with TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        vectors = embeddings(c.rows, cfg)
        np.save(stage / "training-embeddings.npy", vectors)
        frozen = dict(years=years, config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                      cohorts={year:hashlib.sha256((args.output/"cohorts"/f"{year}.jsonl").read_bytes()).hexdigest()
                               for year in years}, models={})
        for arm in ("common", "metadata", "embedding"):
            X = design(c.rows, train, arm, vectors)
            penalty = 0 if arm == "common" else cfg["penalties"][0]
            model = Hazard(cfg["bands"], penalty).fit(X[train], c.ticks[train], c.events[train])
            frozen["models"][arm] = dict(intercepts=model.intercepts.tolist(), weights=model.weights.tolist(), penalty=penalty)
        (stage / "frozen.json").write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n")
        for name in ("training-embeddings.npy", "frozen.json"):
            (stage/name).replace(args.output/name)
