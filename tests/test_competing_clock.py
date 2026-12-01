import unittest

import numpy as np

from stylebench.analysis.competing_clock import CompetingClock


class TestCompetingClock(unittest.TestCase):
    def test_constant_hazard_has_geometric_caller_counts(self):
        clock=CompetingClock(quadrature=256)
        clock.cumulative=.01*np.arange(1001)
        clock.tail=.01
        k=np.array([3,5,20])
        own=np.ones(3);caller=np.full(3,.05)
        # Laplace transform of a Gamma(k, rate) arrival time at a constant revision hazard.
        expect=(.05/.06)**k
        np.testing.assert_allclose(np.exp(clock.log_survival(own,caller,k)),expect,rtol=.006)
        p=clock.probability_longer(own,caller,k)
        self.assertEqual(p[0],1.)
        self.assertTrue(0 < p[2] < p[1] < p[0])
