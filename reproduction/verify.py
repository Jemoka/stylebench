"""Check regenerated estimates against the paper's recorded values and confirm every figure exists."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with (output / "order.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["repository"] == "Aggregate"]
    np.testing.assert_array_equal(
        [r["method"] for r in rows],
        ["Random", "Straight Cox to BT", "History only", "History + code"],
    )
    np.testing.assert_allclose(
        [float(r["accuracy_percent"]) for r in rows],
        [50, 55.270, 72.318, 72.494],
        atol=0.002,
    )
    np.testing.assert_allclose(
        [float(r["nll"]) for r in rows],
        [0.693147, 0.746184, 0.641556, 0.634779],
        atol=0.00005,
    )
    with (output / "agreement.csv").open() as stream:
        assert [(int(r["agree"]), int(r["total"])) for r in csv.DictReader(stream)] == [
            (74, 108),
            (113, 237),
        ]
    with (output / "calibration.csv").open() as stream:
        panel = [
            r
            for r in csv.DictReader(stream)
            if r["previous_lifetime"].startswith("known")
        ]
    np.testing.assert_array_equal([int(r["versions"]) for r in panel], [5673, 5673])
    np.testing.assert_allclose(
        [-float(r["mean_log_score"]) for r in panel], [5.212, 2.198], atol=0.001
    )
    weibull = json.loads((output / "weibull.json").read_text())
    np.testing.assert_allclose(
        [weibull[k]["shape"] for k in ("days", "callers")],
        [0.555310, 0.557289],
        atol=1e-5,
    )
    summary = json.loads((output / "summary.json").read_text())
    np.testing.assert_allclose(summary["pooled_rho"], -0.067866, atol=1e-6)
    with (output / "repositories-table.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 15
    names = [
        "rq1-training-survival",
        "ffmpeg-prior-conditioned-calibration",
        *[
            "claim4-" + s
            for s in ("accuracy", "nll", "repositories-accuracy", "repositories-nll")
        ],
        *[
            "Dec012026-observed_lifetime_facets" + s
            for s in ("", "-stars", "-repositories")
        ],
    ]
    for name in names:
        for ext, header in (("pdf", b"%PDF-"), ("png", b"\x89PNG")):
            with (output / (name + "." + ext)).open("rb") as stream:
                assert stream.read(len(header)) == header, f"Invalid {name}.{ext}"
    print(
        "Verified nine figures, both tables, both clocks, and all four aggregate ranking scores."
    )
