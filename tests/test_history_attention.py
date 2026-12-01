import unittest

import torch

from stylebench.analysis.history_attention import HistoryAttention


class HistoryAttentionTest(unittest.TestCase):
    def test_padded_codes_do_not_change_the_hazard(self):
        torch.manual_seed(4)
        model = HistoryAttention(5, width=8).eval()
        with torch.no_grad():
            model.risk[-1].weight.normal_()
        signals = torch.randn(2, 3, 3)
        old = torch.randn(2, 3, 5)
        new = torch.randn(2, 5)
        mask = torch.tensor([[False, False, False], [True, False, False]])
        prediction = model(signals, mask, new, old)
        self.assertTrue(torch.isfinite(prediction).all())
        old[~mask] = 100.
        signals[~mask] = -30.
        torch.testing.assert_close(model(signals, mask, new, old), prediction)
        old[1, 0] += 8.
        self.assertNotEqual(float(model(signals, mask, new, old)[1].detach()), float(prediction[1].detach()))

    def test_history_only_starts_at_the_shared_curve_and_learns(self):
        model = HistoryAttention(width=8)
        values = model(torch.zeros(2, 3, 3), torch.ones(2, 3, dtype=torch.bool))
        torch.testing.assert_close(values, torch.zeros_like(values))
        (values - 1.).square().mean().backward()
        self.assertGreater(float(model.risk[-1].weight.grad.norm()), 0.)
