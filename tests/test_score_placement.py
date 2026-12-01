import unittest
import numpy as np
from stylebench.analysis.score_placement import ScorePlacement


class PlacementTest(unittest.TestCase):
    def test_deployment_controls_comparison_eligibility(self):
        rule=ScorePlacement()
        args=([0,0,1,3],[0,0,1],[.8,.2,.7])
        old=rule(*args,[True,True,True])
        new=rule(*args,[False,True,True])
        self.assertEqual(old[1],1.)
        np.testing.assert_array_equal(new,[0.,0.,1.])

    def test_causal_predecessors(self):
        with self.assertRaises(ValueError):
            ScorePlacement()([0,1,1],[1],[.5],[True,True])
