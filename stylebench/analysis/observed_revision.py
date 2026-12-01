"""Caller-count revision probabilities when observation can end before the revision."""
import numpy as np


class ObservedRevision:
    """Combine independently specified hazards in the order observation loss, then revision."""

    def __init__(self, revision_curve, revision_tail, loss_curve, loss_tail, origin=3):
        self.origin = origin
        self.revision_tail = float(revision_tail)
        self.loss_tail = float(loss_tail)
        curves = [np.asarray(revision_curve, dtype=float), np.asarray(loss_curve, dtype=float)]
        if self.revision_tail <= 0 or self.loss_tail < 0:
            raise ValueError("The geometric tail requires a positive revision rate")
        if any(c.ndim != 1 or len(c) < 2 or c[0] != 0 or np.any(np.diff(c) < 0) for c in curves):
            raise ValueError("Both cumulative hazard curves must be nondecreasing from zero")
        extent = max(map(len, curves))
        indices = np.arange(extent)
        self.revision, self.loss = [
            c[np.minimum(indices, len(c)-1)] + tail*np.maximum(0, indices-len(c)+1)
            for c, tail in zip(curves, (self.revision_tail, self.loss_tail))
        ]

    def probability_longer(self, revision_risk, loss_risk, membership, counts):
        """Return P(later count > earlier count | recorded revision, unequal counts) for each comparison."""
        r, c = np.asarray(revision_risk), np.asarray(loss_risk)
        groups = np.asarray(membership, dtype=int)
        age = np.asarray(counts, dtype=int) - self.origin
        if r.ndim != 1 or r.shape != c.shape or age.shape != groups.shape or np.any(age < 0):
            raise ValueError("Each known earlier count needs one valid incoming version")
        if np.any(groups < 0) or np.any(groups >= len(r)) or np.any(np.diff(groups) < 0):
            raise ValueError("Comparisons must be grouped by incoming version in chronological order")
        if not np.isfinite(r).all() or not np.isfinite(c).all():
            raise ValueError("Invalid log relative hazard")
        lookup, starts = np.unique(groups, return_index=True)
        stops = np.r_[starts[1:], len(age)]
        result = np.empty(len(age))
        end = len(self.loss)-1
        for first in range(0, len(lookup), 64):
            last = min(first+64, len(lookup))
            ids = lookup[first:last]
            edges = slice(starts[first], stops[last-1])
            k = age[edges]
            row = np.searchsorted(ids, groups[edges])
            revision = np.exp(r[ids].clip(-12,12))[:, None]
            loss = np.exp(c[ids].clip(-12,12))[:, None]
            mass = np.exp(-revision*self.revision[:-1] - loss*(self.loss[1:]-self.loss[1])) * (-np.expm1(-revision*np.diff(self.revision)))
            tail_step = (revision*self.revision_tail + loss*self.loss_tail).ravel()
            first_tail = (np.exp(-revision*self.revision[-1] - loss*(self.loss[-1]+self.loss_tail-self.loss[1])) *
                          (-np.expm1(-revision*self.revision_tail))).ravel()
            tail = first_tail / -np.expm1(-tail_step)
            before = np.column_stack((np.zeros(len(ids)), np.cumsum(mass, axis=1)))
            after = np.column_stack((np.cumsum(mass[:,::-1], axis=1)[:,::-1], np.zeros(len(ids)))) + tail[:,None]
            extra = np.maximum(0, k-end)
            below = before[row,np.minimum(k,end)] + tail[row]*(-np.expm1(-extra*tail_step[row]))
            above = after[row,np.minimum(k+1,end)] * np.exp(-np.maximum(0,k-end+1)*tail_step[row])
            result[edges] = above / np.maximum(above+below, np.finfo(float).tiny)
        result[age == 0] = 1.
        return result
