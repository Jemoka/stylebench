import unittest

import numpy as np
from scipy.special import logit

from stylebench.backtest.design import design
from stylebench.backtest.hazard import Hazard


class DiscreteSurvivalTest(unittest.TestCase):
    def test_zero_ties_band_edges_and_censoring(self):
        model = Hazard([0, 1, 2, 5], 1)
        model.intercepts = logit([.1, .2, .3, .4])
        model.weights = np.empty(0)
        features = np.empty((5, 0))
        actual = model.score(features, [0, 0, 1, 2, 6], [True, False, True, False, True])
        np.testing.assert_allclose(np.exp(actual), [.1, 1, .9*.2, .9*.8, .9*.8*.7**3*.6*.4])
        np.testing.assert_allclose(model.survival(features[:1], [0, 6]), [[1, .9*.8*.7**3*.6]])

    def test_fitting_uses_only_training_covariates(self):
        rows = [dict(callers=x, lines=x, complexity=x, churn=x, position=x, subsystem=str(x))
                for x in (1, 3, 100)]
        features = design(rows, np.array([True, True, False]), "metadata", None)
        self.assertEqual(features.shape, (3, 7))
        np.testing.assert_array_equal(features[:, 0], [-1, 1, 98])
        model = Hazard([0], 0).fit(np.empty((2, 0)), [0, 2], [True, False])
        self.assertAlmostEqual(model.survival(np.empty((1, 0)), [1])[0, 0], 2.5/4, places=5)

    def test_censor_at_integer_leaves_before_next_trial(self):
        from stylebench.backtest.curves import empirical_curve

        horizon, surv, risk = empirical_curve([0, 0, 2], [True, False, False])
        np.testing.assert_equal(horizon, [0, 1, 2])
        np.testing.assert_equal(surv, [1., .5, .5])
        np.testing.assert_equal(risk, [2, 1, 0])
