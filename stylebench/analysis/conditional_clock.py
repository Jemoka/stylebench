"""Estimate a caller-clock distribution in out-of-sample regression tree leaves."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor


class ConditionalClock:
    """Partition histories on survival residuals and estimate leaf hazards on separate rows."""

    def __init__(self, trees=48, depth=4, shrinkage=20., seed=31):
        self.trees = trees
        self.depth = depth
        self.shrinkage = shrinkage
        self.seed = seed

    def fit(self, features, ticks, revised, *, origin=3):
        features = np.asarray(features)
        ticks = np.asarray(ticks, dtype=int)
        revised = np.asarray(revised, dtype=bool)
        if len(features) != len(ticks) or ticks.shape != revised.shape or np.any(ticks < origin) or len(ticks) < 8:
            raise ValueError("Expected aligned data at or above the origin and at least eight observations")
        self.origin = origin
        age = ticks - origin
        stop = age + revised.astype(int)
        self.width = int(age.max()) + 1
        deaths = np.bincount(age[revised], minlength=self.width)
        risk = np.bincount(stop, minlength=self.width + 1)[::-1].cumsum()[::-1][1:]
        self.tail = (deaths.sum() + .5) / (risk.sum() + 1)
        pooled_hazard = (deaths + 2 * self.tail) / (risk + 2)
        self.shared = np.r_[1., np.exp(np.cumsum(np.log1p(-pooled_hazard)))]
        exposure = np.r_[0., np.cumsum(deaths / np.maximum(risk, 1))][stop]
        residual = revised.astype(float) - exposure
        self.members = []
        rng = np.random.default_rng(self.seed)
        for _ in range(self.trees):
            structure, estimation = np.array_split(rng.permutation(len(ticks)), 2)
            tree = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=max(5, len(structure)//80),
                                         max_features=.65, random_state=int(rng.integers(2**30)))
            tree.fit(features[structure], residual[structure])
            leaf = tree.apply(features[estimation])
            nodes = tree.tree_.node_count
            stops = np.zeros((nodes, self.width + 1), dtype=int)
            events = np.zeros((nodes, self.width), dtype=int)
            np.add.at(stops, (leaf, stop[estimation]), 1)
            observed = revised[estimation]
            np.add.at(events, (leaf[observed], age[estimation][observed]), 1)
            at_risk = stops[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
            hazard = (events + self.shrinkage * pooled_hazard) / (at_risk + self.shrinkage)
            curve = np.column_stack((np.ones(nodes), np.exp(np.cumsum(np.log1p(-hazard), axis=1))))
            self.members.append((tree, curve))
        return self

    def survival(self, features, ticks):
        """Predict P(T > t) for one observed count per row."""
        age = np.maximum(0, np.asarray(ticks, dtype=int) - self.origin + 1)
        upper = np.minimum(age, self.width)
        survival = np.zeros(len(features))
        for tree, curve in self.members:
            survival += curve[tree.apply(features), upper]
        extension = np.maximum(0, age - self.width)
        return survival / len(self.members) * np.power(1 - self.tail, extension)

    def probability_longer(self, features, ticks):
        """Condition on unequal durations when comparing against a known earlier count."""
        ticks = np.asarray(ticks, dtype=int)
        above = self.survival(features, ticks)
        below = 1 - self.survival(features, ticks - 1)
        return above / np.maximum(np.finfo(float).tiny, above + below)
