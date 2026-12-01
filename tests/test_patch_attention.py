import unittest
import torch
from stylebench.analysis.patch_attention import PatchAttention


class PatchAttentionTest(unittest.TestCase):
    def test_hidden_patches_cannot_change_a_forecast(self):
        torch.manual_seed(31)
        model=PatchAttention(6,12)
        entry=torch.randn(3,6)
        history=torch.randn(3,4,6)
        relation=torch.randn(3,4,4)
        mask=torch.tensor([[False]*4,[True,False,False,False],[True]*4])
        _,initial=model(entry,history,relation,mask)
        history[~mask] += 100.
        relation[~mask] -= 200.
        _,changed=model(entry,history,relation,mask)
        torch.testing.assert_close(initial,changed)
