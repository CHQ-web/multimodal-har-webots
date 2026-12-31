"""Small deterministic inference invariants. No private data or GPU required."""
import unittest
import numpy as np
import torch
from semantic_z_memory import inputs,plan,branches,selective,Memory,ReferenceGCNTCN
from ost_fusion_i.model import Gated
from semantic_z_report import paired


class MemoryInterventions(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((76,17,4),np.float32)
        self.x[...,2:]=1
        self.x[32:40]=0
        self.m=np.zeros((76,5),np.float32)
        self.m[:,3:]=1
        self.tid=np.ones(76,int)
        self.seg=self.tid.copy()
        self.ticks=np.arange(31,76)

    def masks(self,n=76):
        return plan(self.x[:n],self.m[:n],self.tid[:n],self.seg[:n],self.ticks[self.ticks<n])

    def test_no_future_or_stale_reset(self):
        mask,veto=self.masks()
        self.assertFalse(mask[:9].any())
        np.testing.assert_array_equal(np.flatnonzero(mask[9,:,0]),np.arange(23,31))
        self.assertEqual(mask[39,:,0].sum(),1)
        self.assertFalse(mask[40:].any())
        for n in (35,40,41,43,60,72):
            for part,result in zip(self.masks(n),(mask,veto)):
                np.testing.assert_array_equal(part,result[:n-31])

    def test_identity_and_detection_gap(self):
        for v in (self.tid,self.seg,self.m[:,4]):
            v[37]=0
            self.assertFalse(self.masks()[0].any())
            v[37]=1
        self.tid[41:]=2
        self.assertFalse(self.masks()[0][10:].any())

    def test_selective_motion_and_confidence(self):
        logits=np.zeros((5,1,4,3))
        logits[4]=1
        logits[0,0,-1,0]=8
        p,use=selective(logits,np.array([0,1,0,0],bool),np.array([1,1,0,1],bool))
        np.testing.assert_array_equal(use,[[1,0,0,0]])
        np.testing.assert_array_equal(p[0,0],np.ones(3))
        np.testing.assert_array_equal(p[0,1:],logits[0,0,1:])

    def test_weight_tracks_duration_and_confidence(self):
        self.x[36:40,:,2:]=1
        self.x[36,:,2]=.8
        mask,_=self.masks()
        np.testing.assert_allclose(mask[5,27:31,1],.4,atol=1e-6)

    @torch.no_grad()
    def test_original_forward_and_no_missing(self):
        torch.manual_seed(17)
        gate=Gated(ReferenceGCNTCN()).gate.state_dict()
        net=Memory(ReferenceGCNTCN(),gate,"J3").eval()
        x=torch.rand(3,32,17,4)
        x[...,3]=1
        x[1:,14:22]=0
        m=torch.rand(3,32,5)
        m[...,4]=1
        mask=torch.zeros(3,32,2)
        mask[1,14:22]=1
        logits,info=branches(net,x,m,mask)
        torch.testing.assert_close(net(x,m),logits[0])
        torch.testing.assert_close(logits[:,0],logits[0,0].expand(5,3))
        torch.testing.assert_close(logits[3,1],logits[4,1])
        torch.testing.assert_close(logits[3,2],logits[0,2])
        self.assertEqual(info[1,1].item(),8*17)
        self.assertTrue(0<info[1,0]<1)
        held,_=inputs(x,m)
        alpha=net.alpha(x,m,held)
        torch.testing.assert_close(alpha[:,22],torch.ones_like(alpha[:,22]))

    def test_report_new_errors(self):
        b=dict(source="s",case="pose",h=32,clip=1,seed=1,arm="Z0",early3=0,
               fixed_relapse=0,ms=120,stable300=1)
        r=paired([b,dict(b,arm="Z3",fixed_relapse=1,ms=200,stable300=0)])[-1]
        self.assertEqual((r["induced"],r["avoided"],r["delay_delta"]),(1,0,80))

    def test_gap_limit_after_return(self):
        from diagnose_semantic_z import gait_clock
        from semantic_s_policy import gait
        frames=np.arange(32)
        ns=frames*40000000
        for missing,gap in ((5,240),(6,280),(8,360)):
            x=self.x[:32].copy()
            x[-missing-1:-1]=0
            args=x,frames,ns,np.ones(32,bool)
            self.assertEqual(gait_clock(*args)[2],gap)
            self.assertEqual(bool(np.isfinite(gait(*args)).all()),gap<=240)

    def test_no_future_gap_before_return(self):
        from diagnose_semantic_z import gait_clock
        from semantic_s_policy import gait
        frames=np.arange(32)
        x=self.x[:32].copy()
        x[-8:]=0
        args=x,frames,frames*40000000,np.ones(32,bool)
        self.assertEqual(gait_clock(*args)[2],40)
        self.assertTrue(np.isfinite(gait(*args)).all())


if __name__=="__main__":
    unittest.main()
