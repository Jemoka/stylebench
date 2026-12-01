"""Issue a permanent score among previously observed versions eligible for comparison."""
import numpy as np


class ScorePlacement:
    def __init__(self, penalty=0.01):
        if penalty < 0:
            raise ValueError("The distance penalty must be nonnegative")
        self.penalty = penalty

    def position(self, previous, probabilities):
        """Maximize expected correct comparisons for one entry while holding earlier scores fixed."""
        if not len(previous):
            return 0.
        order = np.argsort(previous, kind="stable")
        prior = previous[order]
        cuts = np.r_[0, np.flatnonzero(np.diff(prior)) + 1, len(prior)]
        values = np.r_[prior[0]-1, (prior[:-1]+prior[1:])/2, prior[-1]+1][cuts]
        expected = np.r_[0, np.cumsum(2*probabilities[order]-1)][cuts]
        return values[np.argmax(expected - self.penalty*values**2)]

    def __call__(self, offsets, predecessors, probabilities, active):
        """Restrict the comparison set to versions active for the deployment cohort at birth."""
        offsets = np.asarray(offsets)
        predecessors = np.asarray(predecessors)
        probabilities = np.asarray(probabilities)
        active = np.asarray(active, dtype=bool)
        if (len(offsets) != len(active)+1 or offsets[0] != 0 or np.any(np.diff(offsets)<0)
                or offsets[-1] != len(predecessors) or probabilities.shape != predecessors.shape):
            raise ValueError("Each entry must have aligned predecessor probabilities")
        if (not np.isfinite(probabilities).all() or ((probabilities<0)|(probabilities>1)).any()
                or np.any(predecessors<0) or np.any(predecessors>=len(active))):
            raise ValueError("Comparison probabilities or version identities are invalid")
        scores = np.zeros(len(active))
        for i in np.flatnonzero(active & (np.diff(offsets)>0)):
            a,b = offsets[i:i+2]
            ids = predecessors[a:b]
            if np.any(ids>=i):
                raise ValueError("A forecast refers to a later or simultaneous version")
            keep = active[ids]
            scores[i] = self.position(scores[ids[keep]], probabilities[a:b][keep])
        return scores
