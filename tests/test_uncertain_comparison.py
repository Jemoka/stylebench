import unittest
from stylebench.analysis.uncertain_comparison import UncertainComparison


class UncertainComparisonTest(unittest.TestCase):
    def test_select_nearest_and_break_exact_ties_by_recency(self):
        selected=UncertainComparison()([3,3,3,4,4],[0,1,2,0,3],[.51,.49,.49,.45,.5],
                                       [True,True,True,True,False])
        self.assertEqual(selected,{3:2,4:3})

    def test_reject_future_reference(self):
        with self.assertRaises(ValueError):
            UncertainComparison()([1],[2],[.5],[True])
