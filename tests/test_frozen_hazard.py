import unittest

import torch

from stylebench.analysis.frozen_hazard import FrozenHazard


class TestFrozenHazard(unittest.TestCase):
    def test_discrete_mass_and_right_censoring(self):
        clock=FrozenHazard([3,4,5,5,9],[True,True,False,True,True])
        count=torch.tensor([3,4,5,40])
        risk=torch.full((4,),.3,requires_grad=True)
        death=clock.log_likelihood(risk,count,torch.ones(4,dtype=torch.bool))
        censor=clock.log_likelihood(risk,count,torch.zeros(4,dtype=torch.bool))
        survive_after=clock.log_likelihood(risk,count+1,torch.zeros(4,dtype=torch.bool))
        torch.testing.assert_close(death.exp(),censor.exp()-survive_after.exp())
        probability=clock.probability_longer(risk,count)
        restored=FrozenHazard.from_baseline(**clock.state_dict())
        torch.testing.assert_close(restored.probability_longer(risk,count),probability)
        self.assertEqual(probability[0],1)
        self.assertTrue(torch.all(probability[1:]<probability[:-1]))
        (-death.mean()).backward()
        self.assertTrue(torch.isfinite(risk.grad).all())
