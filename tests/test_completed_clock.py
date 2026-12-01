import unittest

import numpy as np
from stylebench.analysis.completed_clock import CompletedClock


class CompletedClockTest(unittest.TestCase):
    def test_reference_reproduces_empirical_strict_order(self):
        model = CompletedClock([3,4,8],[2,1,1],[0,.2,.8],[.2,.3,.4])
        np.testing.assert_allclose(model.probability_longer([.3,.3,.3],.3,[3,4,8]),[2.5/3,1.5/4,.5/4])

    def test_constant_hazard_favors_shorter_counts_at_higher_risk(self):
        model = CompletedClock([3,4,8],[2,1,1],[0,.2,1.],[.2,.2,.2])
        low, high = model.probability_longer([-1,1],0,[4,4])
        self.assertGreater(low,high)
