import unittest
import numpy as np
from stylebench.analysis.conditional_clock import ConditionalClock


class ConditionalClockTest(unittest.TestCase):
    def test_censoring_and_threshold_order(self):
        x = np.repeat([[0.], [1.]], 40, axis=0)
        t = np.repeat([4, 12], 40)
        observed = np.ones(len(t), bool)
        observed[::5] = False
        model = ConditionalClock(12, depth=2, shrinkage=2).fit(x, t, observed)
        low = model.probability_longer(x[[0, -1]], np.array([6, 6]))
        self.assertGreater(low[1], low[0])
        np.testing.assert_allclose(model.probability_longer(x[:2], [3, 3]), 1.)
        tail = model.survival(x[:3], [4, 10, 30])
        self.assertTrue(np.all(np.diff(tail) <= 0))
