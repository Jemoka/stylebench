import unittest

import numpy as np

from stylebench.analysis.comparison_population import ComparisonPopulation


class ComparisonPopulationTest(unittest.TestCase):
    def test_pooled_strict_order_and_unseen_group(self):
        t = [3, 4, 4, 9]
        model = ComparisonPopulation().fit(t, np.ones(4), [0, 0, 1, 1])
        # At four, the two ties leave one version on either side. At nine all three lose.
        np.testing.assert_allclose(model.probability_longer([4, 9], [88, 88]), [.5, .125])

    def test_rescaling_weights_and_omitting_zero_mass(self):
        t = [3, 4, 9, 100]
        groups = [0, 1, 1, 2]
        a = ComparisonPopulation().fit(t, [1, 3, 2, 0], groups)
        b = ComparisonPopulation().fit(t[:3], [5, 15, 10], groups[:3])
        np.testing.assert_allclose(a.probability_longer([3, 4, 9], [0, 1, 2]),
                                   b.probability_longer([3, 4, 9], [0, 1, 2]))

    def test_shrink_tails_before_removing_ties(self):
        model = ComparisonPopulation(prior_versions=2).fit([3, 5, 5, 8], [1]*4, [0, 0, 0, 1])
        # Within group 1, P(T<5)=0 and P(T>5)=1. Its effective size is one.
        less = 2 / 3 * .25
        more = 2 / 3 * .25 + 1 / 3
        self.assertAlmostEqual(model.probability_longer([5], [1])[0],
                               (more + .125) / (less + more + .25))
