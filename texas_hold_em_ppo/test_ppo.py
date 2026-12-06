"""CPU unit tests, no PettingZoo installation needed."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from .agents.ppo_agent import PPOAgent
from .rollout import RolloutBuffer, Step
from .training import ppo_update
from .config import TrainConfig

class TestPPO(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(7)
        self.agent=PPOAgent()
        self.obs=np.zeros(72,dtype=np.float32); self.obs[:2]=1
        self.mask=np.array([1,0,1,0],dtype=np.int8)
    def test_mask_and_checkpoint(self):
        state=self.agent.encode(self.obs,self.mask)
        self.assertEqual(state.shape,(128,))
        for _ in range(30): self.assertIn(self.agent.sample(state,self.mask)[0],(0,2))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pth'; self.agent.save(p); other=PPOAgent.load(p)
            for a,b in zip(self.agent.net.parameters(),other.net.parameters()): torch.testing.assert_close(a,b)
    def test_gae(self):
        b=RolloutBuffer(); state=self.agent.encode(self.obs,self.mask)
        b.add_hand([Step(state,self.mask,0,0.,0.5,0.),Step(state,self.mask,2,0.,0.2,2.)],1.,1.)
        np.testing.assert_allclose(b.returns,[2.,2.]); b.add_hand([Step(state,self.mask,0,0.,0.,-1.)],1.,1.); self.assertEqual(b.returns[-1],-1.)
    def test_update(self):
        b=RolloutBuffer(); state=self.agent.encode(self.obs,self.mask)
        for i in range(64):
            a,l,v=self.agent.sample(state,self.mask); b.add_hand([Step(state,self.mask,a,l,v,1. if a==0 else -1.)],1.,.95)
        before=self.agent.net.actor.weight.detach().clone(); opt=torch.optim.Adam(self.agent.net.parameters(),lr=.003)
        cfg=TrainConfig(batch_size=16,update_epochs=4)
        result=ppo_update(self.agent.net,opt,b,cfg)
        self.assertTrue(all(np.isfinite(v) for v in result.values())); self.assertFalse(torch.equal(before,self.agent.net.actor.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in self.agent.net.parameters()))

if __name__=='__main__': unittest.main()
