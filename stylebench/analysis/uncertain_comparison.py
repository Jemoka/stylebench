"""Select the most uncertain known comparison for each incoming version."""
import numpy as np


class UncertainComparison:
    def __init__(self, width=.05):
        if not 0 <= width <= .5:
            raise ValueError("The probability half-width must lie between zero and one half")
        self.width=width

    def __call__(self, newer, older, probability, eligible):
        newer,older,probability,eligible=map(np.asarray,(newer,older,probability,eligible))
        if not (newer.shape==older.shape==probability.shape==eligible.shape):
            raise ValueError("Comparison columns must have the same shape")
        if (not np.isfinite(probability).all() or np.any((probability<0)|(probability>1))
                or np.any(older>=newer)):
            raise ValueError("Every forecast needs a valid probability and an earlier version")
        selected={}
        for edge in np.flatnonzero(eligible & (np.abs(probability-.5)<=self.width)):
            i=newer[edge]
            rank=(abs(probability[edge]-.5),-older[edge])
            if i not in selected or rank<selected[i][0]:
                selected[i]=(rank,edge)
        return {int(i):int(edge) for i,(_,edge) in selected.items()}
