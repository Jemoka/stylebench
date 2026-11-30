import math
import unittest

import numpy as np
from scipy.special import expit

from stylebench.analysis.design import design
from stylebench.analysis.hazard import Hazard
from stylebench.analysis.pair_utility import BradleyTerry
from stylebench.analysis.same_place import PairStudy


class PairUtilityTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(first_test_year=2018, landmark=3, bands=[0, 1, 3], slope_penalty=2.,
                           region_penalty=1., bootstrap=200, seed=19)
        self.rows = []
        for year in (2017, 2018):
            for site, counts in enumerate(((3, 5, 6), (9, 12, 14))):
                for i, ticks in enumerate(counts):
                    self.rows.append(dict(year=year, path=f"{site}.c", name="f", ticks=ticks,
                                          observed_change=True, callers=i + 1, lines=10 + i + 3*site,
                                          complexity=3, position=.1, churn=0, subsystem="codec"))

    def test_three_arms_score_the_same_winners(self):
        study = PairStudy(self.rows, self.config)
        fit = study.evaluate()
        train, test = study.splits.values()
        X = design(self.rows, np.arange(len(train.rows)), "metadata", None)
        raw = Hazard(self.config["bands"], self.config["slope_penalty"])
        raw.fit(X[:6], np.array([r["ticks"] - 3 for r in train.rows]),
                np.array([r["observed_change"] for r in train.rows]))
        np.testing.assert_allclose(fit["models"]["pooled_raw"]["utility_weights"], -raw.weights)
        regional = fit["models"]["region_raw"]
        shifts = {(s["path"], s["name"]): s["shift"] for s in regional["kill_shifts"]}
        self.assertGreater(abs(shifts[("0.c", "f")] - shifts[("1.c", "f")]), .1)
        hazard = expit(regional["kill_intercepts"][0] - X[6:] @ regional["utility_weights"]
                       + np.array([shifts[r] for r in test.regions]))
        win, lose = hazard[test.winner], hazard[test.loser]
        probability = (1 - win)*lose / ((1 - win)*lose + (1 - lose)*win)
        group = fit["groups"]["test"]
        np.testing.assert_allclose(np.log(probability), group["arms"]["region_raw"]["log_scores"])
        means = {k: v["score"][0] for k, v in group["arms"].items()}
        self.assertGreater(means["bt"], -math.log(2))
        self.assertAlmostEqual(group["paired_differences"]["bt_minus_pooled_raw"][0], means["bt"] - means["pooled_raw"])
        self.assertTrue(all(len(v["log_scores"]) == 6 for v in group["arms"].values()))

    def test_training_independent_of_test_labels_and_features(self):
        before = PairStudy(self.rows, self.config).evaluate()["models"]
        altered = [dict(r, callers=r["callers"] + 1000, ticks=20 - r["ticks"], observed_change=True,
                        subsystem="new") if r["year"] == 2018 else r for r in self.rows]
        self.assertEqual(before, PairStudy(altered, self.config).evaluate()["models"])

    def test_unsupported_comparison_and_identical_features(self):
        one_file = [r for r in self.rows if r["path"] == "0.c"]
        self.assertEqual(PairStudy(one_file, self.config).evaluate()["decision"], "inconclusive")
        self.assertEqual(BradleyTerry(2.).fit(np.zeros((3, 1))).weights.tolist(), [0.])
        with self.assertRaises(ValueError):
            BradleyTerry(2.).fit(np.zeros((0, 1)))

    def test_censored_entries_cannot_affect_any_arm(self):
        fit = PairStudy(self.rows, self.config).evaluate()
        extra = [dict(r, observed_change=False, name="censored", callers=900, ticks=900) for r in self.rows]
        study = PairStudy(extra + self.rows, self.config)
        self.assertEqual(fit, study.evaluate())
        self.assertEqual(study.splits["training"].counts["censored_excluded"], 6)
        self.assertEqual(study.splits["test"].counts["censored_excluded"], 6)
