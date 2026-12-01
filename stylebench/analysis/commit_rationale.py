"""A training-vocabulary log hazard correction from the author's commit message."""
import re

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from .anchored_hazard import ProportionalRisk


class CommitRationale:
    def __init__(self, penalty, include_body):
        self.penalty = penalty
        self.include_body = include_body
        self.vocabulary = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=32768,
                                          sublinear_tf=True, token_pattern=r"(?u)\b\w[\w-]+\b")

    def text(self, message):
        subject, body = message
        value = subject + ("\n" + body[:12000] if self.include_body and body.strip() else "")
        value = re.sub(r"(?i)https?://\S+", " url ", value)
        value = re.sub(r"(?i)[\w.+-]+@[\w.-]+\.[a-z]+", " email ", value)
        return re.sub(r"(?i)\b[0-9a-f]{8,40}\b", " commitid ", value)

    def design(self, messages):
        words = self.vocabulary.transform(self.text(m) for m in messages)
        return hstack((csr_matrix(np.ones((words.shape[0], 1))), words), format="csr")

    def fit(self, unique_messages, row_ids, offset, exposure, increment, event):
        self.vocabulary.fit(self.text(m) for m in unique_messages)
        inputs = self.design(unique_messages)[row_ids]
        fit = minimize(ProportionalRisk.loss, np.zeros(inputs.shape[1]), jac=True, method="L-BFGS-B",
                       args=(inputs, offset, exposure, increment, event, self.penalty),
                       options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-7, "maxcor": 20})
        if not fit.success:
            raise ValueError(f"Commit rationale model failed to converge: {fit.message}")
        self.coefficients = fit.x
        self.iterations = int(fit.nit)
        return self

    def __call__(self, messages):
        return self.design(messages) @ self.coefficients
