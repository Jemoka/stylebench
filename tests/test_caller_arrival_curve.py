import unittest
import numpy as np
from stylebench.analysis.caller_arrival_curve import CallerArrivalCurve


class CallerArrivalCurveTest(unittest.TestCase):
    def test_cumulative_intensity_and_its_inverse(self):
        curve=CallerArrivalCurve()
        curve.rates=np.array([.1,.2,.3,.4,.5,.6])
        t=np.array([0.,1.,8.,9.,32.,500.,2048.,2500.])
        for multiplier in (.4,1.,4.):
            exposure=curve.exposure(t,multiplier)
            np.testing.assert_allclose(curve.time_at(exposure,multiplier),t)
        self.assertAlmostEqual(curve.exposure(9.,1.),1.)

    def test_event_age_boundaries_and_person_time(self):
        curve=CallerArrivalCurve().fit([8,9,40],[1,1,1],[8,9,33],np.zeros((3,1)))
        np.testing.assert_array_equal(curve.events,[1,1,1,0,0,0])
        np.testing.assert_array_equal(curve.person_commits,[24,25,8,0,0,0])
