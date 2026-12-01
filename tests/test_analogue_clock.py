import unittest

import numpy as np

from stylebench.analysis.analogue_clock import AnalogueClock


class AnalogueClockTest(unittest.TestCase):
    def test_forbidden_lineage_returns_pooled_odds_and_handles_ties(self):
        x = np.eye(4, dtype=np.float32)
        t = np.array([3, 4, 4, 9])
        clock = AnalogueClock(dimensions=2).fit(x, x[::-1], x, [1]*4, t, t)
        p = clock.probability_longer(x[:2], x[1:3], x[:2], [1, 1], [4, 9], True)
        np.testing.assert_allclose(p, [.5, .125])

    def test_other_functions_can_shift_a_prediction(self):
        x = np.eye(6, dtype=np.float32)
        t = np.array([4, 4, 4, 6, 6, 6])
        clock = AnalogueClock().fit(x, x[::-1], x, [1]*3+[2]*3, t, t)
        p = clock.probability_longer(x[:2], x[:2], x[:2], [1, 2], [5, 5], False)
        self.assertGreater(p[0], .5)
        self.assertLess(p[1], .5)
