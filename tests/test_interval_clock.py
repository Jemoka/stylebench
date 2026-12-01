import unittest

import numpy as np

from stylebench.analysis.interval_clock import IntervalClock


class TestIntervalClock(unittest.TestCase):
    def test_exposure_and_censor_at_boundary(self):
        clock = IntervalClock([3, 5])
        row, interval, steps, fraction = clock.observations([3, 4, 5, 9], [False, True, False, True])
        np.testing.assert_array_equal(row, [1, 2, 3, 3])
        np.testing.assert_array_equal(interval, [0, 0, 0, 1])
        np.testing.assert_array_equal(steps, [2, 2, 2, 5])
        np.testing.assert_allclose(fraction, [.5, 0., 0., .2])

    def test_conditional_order_and_open_tail(self):
        clock = IntervalClock([3, 5]).fit([3, 4, 5, 9], [True, True, False, True])
        hazard = 1/(1+np.exp(-clock.log_odds))
        offsets = np.zeros((3, 2))
        survival = np.exp(clock.log_survival(offsets, [3, 5, 12]))
        np.testing.assert_allclose(survival,[1., (1-hazard[0])**2, (1-hazard[0])**2*(1-hazard[1])**7])
        p = clock.probability_longer(offsets,[3, 5, 12])
        self.assertEqual(p[0], 1.)
        self.assertTrue(0 < p[2] < p[1] < 1)
