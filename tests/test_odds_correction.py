import unittest

import numpy as np

from stylebench.analysis.odds_correction import correct_odds


class TestOddsCorrection(unittest.TestCase):
    def test_preserves_the_matched_baseline_and_structural_extremes(self):
        np.testing.assert_allclose(correct_odds([.2,.8],[.9,1.],[.9,1.]),[.2,.8])
        np.testing.assert_allclose(correct_odds([0,1],[.9,.1],[.5,.5]),[0,1])
        self.assertAlmostEqual(correct_odds(.5,.8,.5),.8)
