"""Fit the paper's shared, code, predecessor and tracking hazards on a historical prefix."""

from datetime import datetime, timezone

import numpy as np

from stylebench.analysis.anchored_hazard import ProportionalRisk, predecessor_exposures
from stylebench.analysis.observed_revision import ObservedRevision
from stylebench.analysis.predecessor_curve import PredecessorCurve


def baseline(ticks, event):
    """Estimate the discrete population hazard with two pooled pseudo-exposures per step."""
    age = ticks - 3
    width = int(age.max()) + 1
    deaths = np.bincount(age[event], minlength=width)
    risk = np.bincount(age + event, minlength=width + 1)[::-1].cumsum()[::-1][1:]
    tail = (deaths.sum() + 0.5) / (risk.sum() + 1)
    increments = -np.log1p(-(deaths + 2 * tail) / (risk + 2))
    # The original FrozenHazard checkpoint stored its buffers in float32.
    return PredecessorCurve(
        np.r_[0.0, increments.cumsum()].astype(np.float32), np.float32(-np.log1p(-tail))
    )


def deadline(dates, year):
    """Return log days from birth until the end of the specified observation period."""
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp()
    return np.log1p(np.maximum(0, end - dates) / 86400)


class HazardFit:
    """A shared revision curve and its two fitted risk multipliers, optionally with tracking loss."""

    def __init__(self, blocks, labels, cut, penalty, width=1125, calendar=False):
        ids, ticks, events = zip(*labels, strict=True)
        t, e = np.concatenate(ticks), np.concatenate(events)
        self.completed = np.sort(t[e])
        self.width = width
        self.base = baseline(t, e)
        h = self.base.exposure(t)
        step = self.base.exposure(t + 1) - h
        x = np.concatenate([b.x[i, :width] for b, i in zip(blocks, ids, strict=True)])
        zero = np.zeros(len(t))
        self.source = ProportionalRisk(penalty).fit(x, zero, h, step, e)
        features = [self.context(b, calendar) for b in blocks]
        raw = np.concatenate([s[i] for (s, _), i in zip(features, ids, strict=True)])
        history = np.concatenate(
            [f[i] for (_, f), i in zip(features, ids, strict=True)]
        )
        self.correction = ProportionalRisk(penalty).fit(history, raw, h, step, e)
        risk = raw + self.correction(history)
        # With a common correction, all groups share the same nine hazard increments.
        groups = np.zeros(len(t), dtype=int)
        self.base.fit(self.base.observations(t, e, risk, groups), None)
        curves, tails = self.base.curves()
        self.calibrated = PredecessorCurve(curves[0], tails[0])
        if not calendar:
            loss_age = t + e
            self.loss = baseline(loss_age, ~e)
            lh = self.loss.exposure(loss_age)
            days = np.concatenate(
                [deadline(b.dates[i], cut) for b, i in zip(blocks, ids, strict=True)]
            )
            self.tracking = ProportionalRisk(penalty).fit(
                np.column_stack((x, history, days)),
                zero,
                lh,
                self.loss.exposure(loss_age + 1) - lh,
                ~e,
            )

    def context(self, block, calendar=False):
        """Summarize only predecessors whose revision had already been observed at entry."""
        source = np.concatenate(
            [
                self.source(block.x[start : start + 1024, : self.width])
                for start in range(0, len(block.index), 1024)
            ]
        )
        counts = block.counts
        if calendar:
            with np.load(block.directory / "days.npz") as z:
                counts = z["previous_days"] + 3
        midpoint = (self.base.exposure(counts) + self.base.exposure(counts + 1)) / 2
        history = predecessor_exposures(
            block.offsets, block.older, counts, source, midpoint
        )
        return source, history

    def forecast(self, block, year=2022):
        """Return one risk per version and two probabilities for each known predecessor."""
        source, history = self.context(block)
        eta = source + self.correction(history)
        tracking = np.empty(len(eta))
        for start in range(0, len(eta), 1024):
            part = slice(start, start + 1024)
            x = np.column_stack(
                (
                    block.x[part, : self.width],
                    history[part],
                    deadline(block.dates[part], year),
                )
            )
            tracking[part] = self.tracking(x)
        law = ObservedRevision(
            self.calibrated.cumulative,
            self.calibrated.tail,
            self.loss.cumulative,
            self.loss.tail,
        )
        direct = law.probability_longer(eta, tracking, block.now, block.counts)
        below = np.searchsorted(self.completed, block.counts, side="left")
        above = len(self.completed) - np.searchsorted(
            self.completed, block.counts, side="right"
        )
        return eta, direct, (above + 0.5) / (below + above + 1)
