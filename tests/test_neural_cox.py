"""Check both neural objectives against a hand-enumerated tied risk set."""
import unittest

import torch

from stylebench.analysis.neural_cox import BreslowRiskSets


class NeuralCoxTests(unittest.TestCase):
    def test_fixed_and_profiled_likelihoods(self):
        risk = BreslowRiskSets([0, 0, 1, 2, 0], [True, True, False, True, False])
        eta = torch.tensor([-.1, .3, .6, -.2, 2.], dtype=torch.double, requires_grad=True)
        event_term = eta[0] + eta[1] + eta[3]
        r1, r3 = eta[:4].exp().sum(), eta[3].exp()
        expected = {True: (.5*(r1-4) + r3-1-event_term)/3,
                    False: (2*(r1/4).log() + r3.log()-event_term)/3}
        for fixed, target in expected.items():
            loss = risk.loss(eta, fixed=fixed)
            torch.testing.assert_close(loss, target)
            torch.testing.assert_close(torch.autograd.grad(loss,eta)[0],
                                       torch.autograd.grad(target,eta,retain_graph=True)[0])
