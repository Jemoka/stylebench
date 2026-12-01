import unittest

import torch

from stylebench.analysis.weibull_clock import WeibullClock


class DiscreteLifetimeTest(unittest.TestCase):
    def test_known_exponential_curve_and_censor(self):
        model = WeibullClock(1, components=1)
        with torch.no_grad():
            model.log_scale.fill_(0.)
        x = torch.zeros((3, 1))
        t = torch.arange(3.)
        torch.testing.assert_close(model.log_survival(x, t), -t)
        y = model.log_likelihood(x, t, torch.tensor([True, False, True]))
        self.assertAlmostEqual(float(y[1].detach()), -1.)
        torch.testing.assert_close(y[[0, 2]].exp(), torch.exp(-t[[0, 2]]) * (1 - torch.exp(torch.tensor(-1.))))
        p = model.probability_longer(x, torch.tensor([3., 4., 5.]))
        self.assertEqual(float(p[0].detach()), 1.)
        self.assertTrue(torch.all(p[:-1] > p[1:]))
