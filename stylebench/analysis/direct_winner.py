"""Two-stage binary prediction from entry features and completed predecessor lifetimes."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class DirectWinner:
    """Estimate the chance that a new version outlasts a known predecessor."""

    def __init__(self, inverse_penalty):
        self.source, self.history = [
            make_pipeline(StandardScaler(), LogisticRegression(C=inverse_penalty, max_iter=1500, tol=1e-7))
            for _ in range(2)
        ]

    @staticmethod
    def thresholds(count):
        if np.any(count < 3):
            raise ValueError("A known predecessor must have reached three caller changes")
        age = np.log(count / 3)
        knots = np.log(np.array([4, 6, 9, 13, 21, 41, 81]) / 3)
        return np.column_stack((count == 3, age, np.maximum(age[:, None] - knots, 0.)))

    def history_inputs(self, block, edges):
        x, now, older, counts, offsets = block
        scaler, classifier = self.source.steps[0][1], self.source.steps[1][1]
        width = x.shape[1]
        coef = classifier.coef_[0, :width] / scaler.scale_[:width]
        code = x @ coef - scaler.mean_[:width] @ coef
        lengths = np.diff(offsets)
        distance = offsets[now + 1] - np.arange(len(now))
        past = np.log(counts / 3)
        previous_code = code[older]
        values = [code]
        for window in (1, 4, 16, 32):
            take = distance <= window
            n = np.minimum(lengths, window)
            values.append(np.log1p(n))
            for a in (past, past ** 2, previous_code, past * previous_code):
                total = np.bincount(now[take], weights=a[take], minlength=len(x))
                values.append(total / np.maximum(n, 1))
        summary = np.column_stack(values)
        return np.column_stack((self.thresholds(counts[edges]), summary[now[edges]],
                                code[older[edges]], np.log1p(distance[edges])))

    def fit(self, blocks, selections, labels):
        source, target = [], np.concatenate(labels)
        for block, select in zip(blocks, selections, strict=True):
            x, now, _, counts, _ = block
            source.append(np.column_stack((x[now[select]], self.thresholds(counts[select]))))
        self.source.fit(np.concatenate(source), target)
        history = [self.history_inputs(block, select) for block, select in zip(blocks, selections, strict=True)]
        self.history.fit(np.concatenate(history), target)
        for stage in (self.source, self.history):
            if max(stage[-1].n_iter_) >= stage[-1].max_iter:
                raise RuntimeError("Logistic fit exhausted its iteration budget")
        return self

    def probability(self, block, edges):
        probabilities = self.history.predict_proba(self.history_inputs(block, edges))[:, 1]
        return np.where(block[3][edges] == 3, 1 - 1e-6, probabilities).clip(1e-6, 1 - 1e-6)
