import unittest
import numpy as np
from stylebench.analysis.deadline_adjustment import DeadlineAdjustment


class DeadlineAdjustmentTest(unittest.TestCase):
    def test_full_window_and_conditional_strict_counts(self):
        correction=DeadlineAdjustment([3,5,7,7],[2,1,8,10],0)
        # The tie at five is excluded. At two days one shorter and no longer outcome has finished.
        expected=np.log(.5/1.5)-np.log(2.5/1.5)
        np.testing.assert_allclose(correction([5,5],[2.,10.]),[expected,0.])

    def test_checks_and_shrinkage(self):
        args=([3,7,7],[1,4,6])
        raw=DeadlineAdjustment(*args,strength=0)([5],[1])[0]
        shrunk=DeadlineAdjustment(*args)([5],[1])[0]
        self.assertLess(raw,shrunk)
        self.assertLess(shrunk,0.)
        with self.assertRaises(ValueError):
            DeadlineAdjustment(*args)([5],[-1])
