import unittest
import numpy as np
from stylebench.analysis.geometric_clock import GeometricBaseline


class BaselineTest(unittest.TestCase):
    def test_one_component_includes_censored_exposure(self):
        model=GeometricBaseline(1).fit(np.array([0,2,4]),np.array([True,True,False]))
        self.assertAlmostEqual(model.probability[0],6.5/9.)
        self.assertEqual(model.prior.tolist(),[1.])
