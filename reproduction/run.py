"""Regenerate the paper figures and tables from versioned observations and frozen forecasts."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Retrain every hazard and ranking arm before plotting",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT / "data"):
        parser.error("Choose an output directory outside the immutable input directory")
    for line in (ROOT / "checksums.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            parser.error(
                f"Missing or changed paper input: {relative}. Restore it from this checkout."
            )
    output.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        STYLEBENCH_OUTPUT=str(output),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="31",
    )
    start = time.perf_counter()
    if args.refit:
        predictions = output / "refitted"
        subprocess.run(
            [sys.executable, ROOT / "refit/train.py", predictions], env=env, check=True
        )
        env["STYLEBENCH_PREDICTIONS"] = str(predictions)
    else:
        env["STYLEBENCH_PREDICTIONS"] = str(ROOT / "data")
    for stage in ("weibull", "calibration", "order", "human"):
        print(f"Running {stage} ...", flush=True)
        subprocess.run(
            [sys.executable, ROOT / "scripts" / f"{stage}.py"], env=env, check=True
        )
    with (ROOT / "data/panel.csv").open() as stream:
        panel = sorted(csv.DictReader(stream), key=lambda r: int(r["stars"]))
    with (output / "repositories-table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "repository",
                "url",
                "stars",
                "pre_2023_commits",
                "first_year",
                "last_year",
            ]
        )
        for r in panel:
            writer.writerow(
                [
                    r["repository"],
                    "https://github.com/" + r["repository"],
                    r["stars"],
                    r["pre2023_mainline_commits"],
                    r["first_utc"][:4],
                    r["last_utc"][:4],
                ]
            )
    subprocess.run([sys.executable, ROOT / "verify.py", output], env=env, check=True)
    print(f"Saved results to {output} in {time.perf_counter() - start:.1f} seconds.")
