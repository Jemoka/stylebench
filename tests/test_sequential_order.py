import unittest

import torch

from stylebench.analysis.sequential_order import SequentialOrder


class TimingTest(unittest.TestCase):
    def test_later_durations_cannot_change_an_already_issued_score(self):
        model = SequentialOrder(2).eval()
        x = torch.ones((1, 4, 2))
        earlier = torch.tensor([[3., -3., 3., 2.]])
        revised = earlier.clone()
        revised[:, 2:] *= -1
        old = model(x, earlier)
        new = model(x, revised)
        torch.testing.assert_close(old[:, :3], new[:, :3])
        self.assertGreater(float(old[0, 1].detach()), float(old[0, 0].detach()))
        torch.testing.assert_close(old[:, :2], model(x[:, :2], earlier[:, :2]))

    def test_hard_forecast_has_a_training_gradient(self):
        model = SequentialOrder(3)
        x = torch.ones((2, 3, 3))
        odds = torch.tensor([[.2, -.4, -2.], [-.3, .8, 0.]])
        values = model(x, odds)
        (values[:, -1] - values[:, 0]).mean().backward()
        self.assertGreater(float(model.adjust[-1].weight.grad.abs().sum()), 0.)
