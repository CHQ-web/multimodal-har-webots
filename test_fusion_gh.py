import unittest

import torch
from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_gh.model import history, weights, forward, predict


class FusionHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_per_joint_no_cross_window(self):
        x = torch.zeros(2,32,17,4)
        x[0,4,2] = torch.tensor([.5,.7,.8,1.])
        x[0,12,2] = torch.tensor([.1,.2,.6,1.])
        x[0,6,3] = torch.tensor([.4,.2,.5,1.])
        before = x.clone()
        held,age = history(x)
        self.assertTrue(torch.equal(x,before))
        self.assertFalse(held[1].any())
        self.assertFalse(held[0,:4].any())
        self.assertEqual(age[0,3,2],-1)
        self.assertEqual(age[0,11,2],7)
        self.assertEqual(age[0,11,3],5)
        self.assertEqual(age[0,12,2],0)
        self.assertTrue(torch.equal(held[0,11,2],x[0,4,2]))
        self.assertTrue(torch.equal(held[0,14,2],x[0,12,2]))
        x[:,12:] = 1
        self.assertTrue(torch.equal(history(x)[0][:,:12],held[:,:12]))

    def test_decay_and_missing_motion(self):
        age = torch.tensor([[0,8,16,-1,-1,16]]).unsqueeze(-1).expand(-1,-1,17)
        m = torch.ones(1,6,5)
        m[:,4:,4] = 0
        p,q = weights(age,m)
        torch.testing.assert_close(p.flatten(),torch.tensor([.5,1/3,.2,0.,0.,1.]))
        torch.testing.assert_close(q.flatten(),torch.tensor([.5,2/3,.8,1.,0.,0.]))

    def test_unobserved_history_cannot_become_real_evidence(self):
        x = torch.zeros(1,32,17,4)
        x[:,0] = 1
        held,age = history(x)
        self.assertTrue(held[0,16,:,3].all())
        wp,_ = weights(age,torch.ones(1,32,5))
        self.assertAlmostEqual(wp[0,16].item(),.2,places=6)

    @torch.no_grad()
    def test_equal_reliability_restores_original_logits(self):
        torch.manual_seed(100)
        net = ReferenceGCNTCN().eval()
        x,m = torch.rand(4,32,17,4),torch.rand(4,32,5)
        x[...,3] = m[...,4] = 1
        held,age = history(x)
        p,q = weights(age,m)
        torch.testing.assert_close(net(x,m),forward(net,held,m,p,q),rtol=0,atol=0)
        for arm in "GH":
            pred = predict((net,arm),x.numpy(),m.numpy())
            self.assertTrue((pred==net(x,m).argmax(1).numpy()).all())


if __name__=="__main__":
    unittest.main()
