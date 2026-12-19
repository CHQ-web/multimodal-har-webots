import unittest

import torch

from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_gh.model import history
from ost_fusion_i.model import Gated
from ost_fusion_j.model import COUNTS, Memory, features, retained


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        torch.set_num_threads(1)
        self.x = torch.rand(4,32,17,4)
        self.x[...,3] = 1
        self.x[:,0:3,0] = 0
        self.x[:,4:21,1] = 0
        self.x[:,25:] = 0
        self.m = torch.rand(4,32,5)
        self.m[...,4] = 1
        self.m[:,12:17] = 0
        self.base = ReferenceGCNTCN()
        self.gate = Gated(self.base).gate.state_dict()

    def test_initial_fixed_half_life_and_reset(self):
        held,_ = history(self.x)
        fixed = Memory(self.base,self.gate,"J1")
        a = fixed.alpha(self.x,self.m,held)
        self.assertEqual(a[0,:3,0].sum().item(),0.)
        self.assertEqual(a[0,11,1].item(),.5)
        self.assertEqual(a[0,19,1].item(),.25)
        self.assertEqual(a[0,21,1].item(),1.)
        for arm in ("J2","J3"):
            net = Memory(self.base,self.gate,arm)
            torch.testing.assert_close(a,net.alpha(self.x,self.m,held))
            torch.testing.assert_close(fixed(self.x,self.m),net(self.x,self.m))

    def test_per_joint_monotonic_decay_after_learning(self):
        held,_ = history(self.x)
        net = Memory(self.base,self.gate,"J2")
        with torch.no_grad():
            net.decay[2].weight.normal_()
        a = net.alpha(self.x,self.m,held)
        self.assertTrue((a[:,5:21,1]<=a[:,4:20,1]).all())
        self.assertTrue(((0<=a)&(a<=1)).all())
        self.assertTrue((a[:,4:21,2]==1).all())
        self.assertGreater(a[:,-1].std().item(),0.)

    def test_no_information_from_future(self):
        def compute(x,m):
            held,_ = history(x)
            return features(x,m,held)
        before = compute(self.x,self.m)
        self.x[:,14:] = 0
        self.m[:,14:] = 0
        for a,b in zip(before,compute(self.x,self.m)):
            torch.testing.assert_close(a[:,:14],b[:,:14],atol=0,rtol=0)

    def test_exact_reference_with_all_visible(self):
        self.x[...,3] = 1
        y = Memory(self.base,self.gate,"Iplus")(self.x,self.m)
        for arm in ("J1","J2","J3"):
            torch.testing.assert_close(y,Memory(self.base,self.gate,arm)(self.x,self.m),rtol=0,atol=0)

    def test_frozen_parameters_and_restore(self):
        for arm,n in COUNTS.items():
            net = Memory(self.base,self.gate,arm).train()
            self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad),n)
            pred = net(self.x,self.m)
            if n:
                pred.square().sum().backward()
                self.assertTrue(all(p.grad is None for p in self.base.parameters()))
                self.assertEqual(net.encoder.gate[-1].weight.grad is not None,arm in ("Iplus","J3"))
                if net.decay is not None:
                    self.assertGreater(net.decay[2].weight.grad.abs().sum().item(),0.)
            other = Memory(self.base,self.gate,arm)
            other.restore(net.adapter())
            torch.testing.assert_close(pred,other(self.x,self.m))

    def test_integral_does_not_leak_across_gaps(self):
        _,age,idx = features(self.x,self.m,history(self.x)[0])
        rates = torch.ones_like(age,dtype=torch.float32)*.2
        a = retained(rates,age,idx)
        torch.testing.assert_close(a[:,25:,1],a[:,25:,2])
        self.assertAlmostEqual(a[0,25,1].item(),0.818731,places=5)


if __name__=="__main__":
    unittest.main()
