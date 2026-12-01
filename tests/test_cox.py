"""Risk-set and fixed-baseline checks on tied events and censoring."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from stylebench.analysis.cox import CoxHazard


class CoxTests(unittest.TestCase):
    def test_baseline_and_independent_likelihoods(self):
        # Changes at 1, 1 and 3. A censor at 1 still belongs to the first risk set.
        x = np.array([-1., .2, 1.5, -.1, .8])
        event = np.array([1, 1, 0, 1, 0], dtype=bool)
        ticks = np.array([0, 0, 1, 2, 0])
        for fixed in (False, True):
            fit = CoxHazard(2., freeze_baseline=fixed).fit(x[:, None], ticks, event)
            def loss(b):
                risk1 = np.exp(b*x[:4]).sum()
                risk3 = np.exp(b*x[3])
                term = .5*risk1 + risk3 if fixed else 2*np.log(risk1) + np.log(risk3)
                return term - b*x[event].sum() + b*b
            ref = minimize_scalar(loss, bounds=(-3.,3.), method="bounded").x
            np.testing.assert_allclose(fit.weights, [ref], atol=3e-6)
            if fixed:
                np.testing.assert_allclose(fit.increments, [0., .5, 0., 1.])
