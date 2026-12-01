import unittest
import numpy as np
from stylebench.analysis.gamma_rate import GammaRate


class GammaRateTest(unittest.TestCase):
    def test_unit_exponential_mixture(self):
        prior=GammaRate(1.,1.)
        self.assertAlmostEqual(prior.log_survival(2.),-np.log(3.))
        self.assertAlmostEqual(prior.arrival_exposure(1,.75),3.)
        updated=prior.update(3,9.)
        self.assertAlmostEqual(updated.log_survival(10.),-4*np.log(2.))
        self.assertEqual(prior.shape,1.)

    def test_variable_group_activity_implies_more_dispersion(self):
        groups=np.arange(8)
        smooth=GammaRate.fit(groups,np.full(8,2),np.full(8,2.))
        varying=GammaRate.fit(groups,[0,0,0,0,0,0,0,16],np.full(8,2.))
        self.assertLess(varying.shape,smooth.shape)
