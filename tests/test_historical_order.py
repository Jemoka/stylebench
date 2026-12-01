import unittest

import numpy as np

from stylebench.analysis.historical_order import HistoricalOrder


class ForecastTimingTest(unittest.TestCase):
    def test_previous_score_stays_fixed_and_only_confirmed_durations_enter(self):
        for placement in ("accuracy", "likelihood"):
            model = HistoricalOrder(np.log([4, 5, 6, 7]), placement=placement)
            initial = model.issue("target", 1)
            with self.assertRaises(ValueError):
                model.issue("target", 2)
            with self.assertRaises(ValueError):
                model.observe("target", 2, 10, True)
            model.observe("target", 1, 100, True)
            next_score = model.issue("target", 2)
            self.assertLess(next_score, initial)
            self.assertEqual(model.past["target"][0], (initial, 100))
            model.observe("target", 2, 50, False)
            self.assertEqual(len(model.past["target"]), 1)
            self.assertEqual(model.issue("other", 3), initial)

    def test_independence_from_unobserved_current_lifetime(self):
        models = [HistoricalOrder(np.log([4, 5, 6, 7])) for _ in range(2)]
        scores = []
        for model, duration in zip(models, (3, 100)):
            model.issue("site", 1)
            model.observe("site", 1, 3, True)
            scores.append(model.issue("site", 2))
            model.observe("site", 2, duration, True)
        self.assertEqual(scores[0], scores[1])
        self.assertGreater(scores[0], 0.)
