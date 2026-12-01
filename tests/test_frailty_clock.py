import unittest

import numpy as np

from stylebench.analysis.frailty_clock import FrailtyClock


class FrailtyClockTest(unittest.TestCase):
    def test_known_shared_marginal_and_strict_order(self):
        clock = FrailtyClock([3, 4, 4, 7, 9], [True, True, False, True, True], nodes=64)
        s = np.exp(clock.log_survival)
        np.testing.assert_allclose(clock.probability_longer([3, 4]), s[1:3] / (s[1:3] + 1 - s[:2]))
        self.assertEqual(float(clock.probability_longer(3)), 1.)

    def test_completed_lifetime_updates_only_the_later_forecast(self):
        clock = FrailtyClock([3, 4, 5, 8, 9, 20], [True] * 6)
        prior = clock.probability_longer(6)
        short = clock.probability_longer(6, evidence=clock.evidence(3))
        long = clock.probability_longer(6, evidence=clock.evidence(18))
        self.assertLess(short, long)
        self.assertEqual(prior, clock.probability_longer(6))
        np.testing.assert_allclose(clock.evidence(3, revised=False), 0.)
