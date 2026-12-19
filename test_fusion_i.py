import unittest
import torch

from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_i.model import Gated, inputs, gap
from train_fusion_i import corrupt


class LearnedGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        self.x = torch.rand(12,32,17,4)
        self.x[...,3] = 1
        self.x[:,8:20] = 0
        self.m = torch.rand(12,32,5)
        self.m[...,4] = 1
        self.m[:,12:15] = 0

    def test_no_lookahead(self):
        old = inputs(self.x,self.m)
        self.x[:,16:] = 0
        self.m[:,16:] = 0
        new = inputs(self.x,self.m)
        for a,b in zip(old,new):
            torch.testing.assert_close(a[:,:16],b[:,:16])
        self.assertEqual(old[1][0,14,-1].item(),3/32)
        self.assertEqual(old[1][0,14,-2].item(),7/32)
        self.assertEqual(gap(torch.zeros(1,32,dtype=torch.bool))[0,-1].item(),1.)

    def test_initial_parity_and_frozen_backbone(self):
        net = Gated(ReferenceGCNTCN()).train()
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad),418)
        held,s = inputs(self.x,self.m)
        pred = net(self.x,self.m)
        torch.testing.assert_close(pred,net.base(held,self.m),rtol=0,atol=0)
        self.assertTrue(torch.all(net.gains(s)==1))
        pred.square().sum().backward()
        self.assertTrue(all(p.grad is None for p in net.base.parameters()))
        self.assertGreater(net.gate[-1].weight.grad.abs().sum().item(),0.)
        self.assertFalse(net.base.training)

    def test_independent_gains(self):
        net = Gated(ReferenceGCNTCN())
        with torch.no_grad():
            net.gate[-1].bias.fill_(-1.)
        g = net.gains(inputs(self.x,self.m)[1])
        self.assertTrue(torch.all((g>0)&(g<1)))

    def test_masks_repeatable_and_box_reentry(self):
        x = torch.ones(320,32,17,4)
        m = torch.ones(320,32,5)
        z,b,meta = corrupt(x,m,1,2026)
        self.assertEqual(meta,corrupt(x,m,1,2026)[2])
        self.assertNotEqual(meta,corrupt(x,m,2,2026)[2])
        self.assertTrue(x.all() and m.all())
        self.assertTrue((z[z[...,3]==0]==0).all())
        self.assertTrue((b[b[...,4]==0]==0).all())
        first = (b[:,1:,4]>0)&(b[:,:-1,4]==0)
        self.assertTrue(first.any())
        self.assertFalse(b[:,1:,:2][first].any())


if __name__=="__main__":
    unittest.main()
