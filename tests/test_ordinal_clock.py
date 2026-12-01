import unittest

import numpy as np

from stylebench.analysis.ordinal_clock import OrdinalClock


class TestOrdinalClock(unittest.TestCase):
    def test_discrete_bounds_and_within_function_effect(self):
        x=np.tile([[0.],[1.],[2.]],(12,1))
        ticks=np.tile([3,5,10],12)
        groups=np.repeat(np.arange(12),3)
        model=OrdinalClock(.1).fit(x,ticks,groups)
        means,var=model.moments([3,4,5,10,100])
        self.assertTrue(np.isfinite(means).all() and np.all(var>=0))
        self.assertTrue(np.all(np.diff(means)>0))
        _,effects=model.effects(np.array([[0.],[2.]]))
        self.assertGreater(effects[1],effects[0])
        for contrast in (0.,1.):
            self.assertEqual(model.probability_longer(0.,[contrast],[3])[0],1.)
        before=model.probability_longer(0.,[0.,0.],[5,10])
        after=model.probability_longer(0.,[1.,1.],[5,10])
        self.assertTrue(np.all(after>before))
