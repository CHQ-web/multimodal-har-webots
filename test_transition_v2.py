"""Checks for label timing, input interventions and paired recovery metrics."""
import unittest
import numpy as np
import torch

from extract_transition_v2 import changes
from transition_data_v2 import extract
from transition_metrics import confirm,paired,summarize,trace_rows
from ost_fusion_j.transition_eval import rolling,policies,forward,CASES,POLICIES
from ost_fusion_i.model import Gated,inputs
from ost_fusion_j.model import features,Memory
from masked_gcn_tcn import ReferenceGCNTCN


class TransitionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(27)
        self.x = np.ones((1,64,17,4),np.float32)
        self.m = np.ones((1,64,5),np.float32)
        self.direct = [(0,1280,"walk"),(1280,2560,"stand")]

    def test_no_labels_across_holes_or_overlaps(self):
        self.assertEqual(len(list(changes(self.direct))),1)
        self.assertFalse(list(changes([(0,1280,"walk"),(1300,3000,"stand")])))
        self.assertFalse(list(changes([(0,1280,"walk"),(1200,3000,"stand")])))
        self.assertFalse(list(changes([(0,1280,"walk"),(1280,2400,"stand")])))
        self.assertFalse(list(changes([(0,1280,"walk"),(1280,1900,"bend"),(1900,4000,"sit")])))

    def test_bridge_uses_end_not_onset(self):
        e, = changes([(0,950,"walk"),(950,2010,"sitting_down"),(2010,4000,"sit")])
        self.assertEqual((e["old"],e["new"],e["start"],e["boundary"]),(0,2,2010,51))

    def test_continuous_id(self):
        ev, = changes(self.direct)
        d = dict(tick=np.arange(64),pts=np.arange(64)*40,tid=np.ones(64),count=np.ones(64),
                 x=self.x[0],box=np.tile([10,20,100,200],(64,1)))
        self.assertEqual(extract(d,ev)[1],"accepted")
        d["tid"][45] = 2
        self.assertEqual(extract(d,ev)[1],"track_break")
        d["count"][12] = 2
        self.assertEqual(extract(d,ev)[1],"multiple_tracks")

    def test_physical_gap_and_velocity(self):
        x,m,f = rolling(self.x,self.m,"both",16)
        self.assertEqual(x.shape,(33,32,17,4))
        for i in range(33):
            mask = (np.arange(i,i+32)>=24)&(np.arange(i,i+32)<40)
            np.testing.assert_array_equal(mask,f[i].astype(bool))
            self.assertTrue((x[i,mask]==0).all() and (m[i,mask]==0).all())
            self.assertFalse(m[i,0,:2].any())
        self.assertFalse(m[9,-1,:2].any())
        self.assertTrue(m[9,-1,4] and m[10,-1,0])
        self.assertTrue(self.x.all() and self.m.all())

    def test_cut_preserves_unrelated_natural_history(self):
        self.x[:,42:,0]=0
        self.x[:,18,1]=0
        x,m,f = map(torch.from_numpy,rolling(self.x,self.m,"pose",4))
        held,_ = inputs(x,m)
        _,age,idx = features(x,m,held)
        hold,cut,off = policies(x,held,age,idx,f)
        self.assertTrue(hold[0,-1].any() and not cut[0,-1].any())
        self.assertTrue(cut[0,18,1].any() and not off[0,18,1].any())
        self.assertTrue(cut[12,-1,0].any() and not off[12,-1,0].any())

    def test_mask_blocks_older_observation_after_return(self):
        self.x[:,31:38,2]=0
        x,m,f = map(torch.from_numpy,rolling(self.x,self.m,"pose",4))
        held,_ = inputs(x,m)
        _,age,idx = features(x,m,held)
        hold,cut,_ = policies(x,held,age,idx,f)
        self.assertTrue(hold[3,-1,2].any() and not cut[3,-1,2].any())
        self.assertTrue(cut[7,-1,2].any())

    def test_reference_and_causality(self):
        base = ReferenceGCNTCN()
        gate = Gated(base).gate.state_dict()
        nets = [Memory(base,gate,k).eval() for k in ("Iplus","J2","J3")]
        def predict():
            a,b,c = map(torch.from_numpy,rolling(self.x,self.m,"pose",8))
            pred = forward(nets,a,b,c)
            torch.testing.assert_close(pred[::3],torch.stack([n(a,b) for n in nets]))
            return pred
        original = predict()
        self.x[:,42:] = 0
        self.m[:,42:] = 0
        torch.testing.assert_close(original[:,:11],predict()[:,:11],rtol=0,atol=0)

    def test_confirmation_is_third_frame(self):
        self.assertEqual(confirm([2,2,2,1],2,4),2)
        self.assertEqual(confirm([1,2,2,1,2,2,2],2,7),6)
        self.assertEqual(confirm([1,2,2],2,3),3)
        with self.assertRaises(ValueError):
            confirm([1,2],1,3)

    def test_pair_sign_and_censoring(self):
        e = dict(event=0,kind="switch",domain="SAFER",old=0,new=1,bridge="direct",
                 subject="pilot",offset=24,action="Walking->Standing")
        models = [dict(group="J2",training_seed=2026)]
        ok = [0]+[1]*32
        cases = [dict(source=s,frames=n,labels=[[[ok if n==0 or p!="hold" else [0]*33]
                 for p in POLICIES]]) for s,n in CASES]
        pairs = list(paired(trace_rows(dict(conditions=cases,policies=POLICIES),[e],models)))
        self.assertEqual(len(pairs),6)
        summary = summarize(pairs)
        self.assertEqual(summary["delta_grid_ms"],1200)
        self.assertEqual(summary["delta_recheck_ms"],880)
        self.assertEqual(summary["hold_confirmed_pct"],0)
        self.assertEqual(summary["delay_slower"],6)
        self.assertIsNone(summary["responders_delta_ms"])


if __name__=="__main__":
    unittest.main()
