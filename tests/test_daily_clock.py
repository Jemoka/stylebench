import unittest

import numpy as np

from stylebench.analysis.daily_clock import DailyHazard, DailyHistory


class DailyClockTest(unittest.TestCase):
    def test_midday_landmark_ties_and_partial_followup(self):
        # Short synthetic days. A tick at the opening belongs to a later forecast.
        h = DailyHistory([
            dict(times=[1, 4, 5, 5, 15, 16], end_time=25, observed_change=True),
            dict(times=[1, 4, 5], end_time=24, observed_change=False),
            dict(times=[1, 4, 5], end_time=6, observed_change=False),
            dict(times=[1, 4, 5], end_time=6, observed_change=True),
        ], seconds_per_day=10)
        np.testing.assert_array_equal(h.lengths, [3, 1, 0, 1])
        np.testing.assert_array_equal(h.ages["caller"], [0, 1, 3, 0, 0])
        np.testing.assert_array_equal(h.ages["wall"], [0, 1, 2, 0, 0])
        np.testing.assert_array_equal(h.events, [0, 0, 1, 0, 1])
        X = np.empty((4, 0))
        model = DailyHazard().fit(X, h, "none", 100)
        hazard = 2.5 / 6
        np.testing.assert_allclose(np.exp(model.score(X, h)),
                                   [(1-hazard)**2 * hazard, 1-hazard, 1, hazard], rtol=1e-6)

    def test_clock_feature_and_aggregated_gradient(self):
        from scipy.special import expit
        h = DailyHistory([dict(times=[0,1,3,8,12,16], end_time=28, observed_change=True),
                          dict(times=[0,1,3], end_time=32, observed_change=False)], seconds_per_day=5)
        X = np.array([[.3], [-.2]])
        for clock in ("caller", "wall"):
            m = DailyHazard().fit(X,h,clock,100)
            p = m.params
            age, _ = h.clock(clock, p["scaling"])
            design = np.column_stack((np.ones(len(age)), X[h.version], age))
            b = np.r_[p["intercept"], p["features"], p["age"]]
            logits = design @ b
            gradient = design.T @ (expit(logits)-h.events) + np.r_[expit(b[0])-.5,100*b[1:]]
            np.testing.assert_allclose(gradient, 0, atol=5e-5)
            expected = np.array([sum(np.log(expit(logits[h.version==i] * (2*h.events[h.version==i]-1)))) for i in range(2)])
            np.testing.assert_allclose(m.score(X,h),expected)
