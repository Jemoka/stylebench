import unittest

import numpy as np

from stylebench.analysis.order_mixture import OrderMixture


class OrderMixtureTest(unittest.TestCase):
    def test_file_weights_change_the_best_forecast(self):
        winners = np.array([[0, 1], [1, 0], [1, 0]], dtype=float)
        losers = 1 - winners
        model = OrderMixture().fit(winners, losers, [2, .5, .5])
        np.testing.assert_equal(model.weights, [0, 1])
        np.testing.assert_equal(model(winners), [1, 0, 0])

    def test_identical_predictions_prefer_history(self):
        x = np.ones((4, 3))
        for penalty in (0., .005):
            model = OrderMixture(correction_penalty=penalty).fit(x, x, np.ones(4))
            np.testing.assert_equal(model.weights, [1, 0, 0])

    def test_mixture_can_fix_both_component_errors(self):
        x = np.array([[4, -1], [-1, 4.]])
        model = OrderMixture(correction_penalty=.005).fit(x, np.zeros_like(x), [1, 1])
        self.assertTrue(np.all(model(x) > 0))
        self.assertGreater(model.weights[0], .5)
