import unittest
import numpy as np
from ost_floor_l12.candidates import shortlist,choose,associate,temporal,TrackMemory,proposals,gate
from report_semantic2d_floor_l12 import summarize


class TestCandidates(unittest.TestCase):
    def test_top_three(self):
        geo = np.array([.3,.1,.7,.7,.4,-1.])
        opts = shortlist([(i,i) for i in range(6)],geo)
        self.assertEqual([r[1] for r in opts],[2,3,4])
        self.assertEqual(shortlist([(5,5)],geo),[])

    def test_exclusive_assignment_and_abstention(self):
        x,y,z = choose([[dict(start=1,A=.9),dict(start=2,A=.8)],
                        [dict(start=1,A=.89)],[dict(start=3,A=.54)]],'A')
        self.assertEqual([x['start'],y['start']],[2,1])
        self.assertIsNone(z)
        self.assertEqual(list(associate([[]]))[0]['L12-D'],-1)

    def test_no_cross_track_or_stale_history(self):
        mem = TrackMemory()
        p = dict(track_id=3,box=[0,0,100,150])
        mem.prior(p,0).append((0,np.zeros((1,2)),np.array([.7])))
        self.assertEqual(mem.prior(dict(p,track_id=4),10),[])
        self.assertEqual(len(mem.prior(p,250_000_000)),1)
        self.assertEqual(mem.prior(p,250_000_001),[])
        with self.assertRaises(ValueError):
            mem.prior(p,10)

    def test_temporal_geometry(self):
        pts = np.array([[0.,0.],[3.,1.]])
        h = [(10,pts[:1],np.array([.8]))]
        self.assertIsNone(temporal(pts,20,[]))
        self.assertTrue(np.allclose(temporal(pts,20,h),[.8,0]))
        with self.assertRaises(ValueError):
            temporal(pts,9,h)

    def test_gate_never_reassigns(self):
        q = dict(start=5,rank=1,A=.7,B=.7,C=.8,A_beam=5,B_beam=6,C_beam=7,leg=.9,static=0)
        self.assertEqual(gate(q,[dict(C=.78)])[0],'ambiguous')
        self.assertEqual(gate(dict(q,leg=.1),[])[0],'weak_leg')
        self.assertEqual(gate(dict(q,C=.56,leg=.3,static=1),[])[0],'low_reliability')
        self.assertEqual(list(associate([[q]]))[0]['L12-D'],7)
        self.assertEqual(list(associate([[dict(q,leg=.05)]]))[0]['L12-D'],-1)

    def test_pose_and_validity(self):
        p = dict(box=[0,0,60,180],scores=np.ones(17))
        uv = np.array([[30.,120.],[31.,120.],[32.,120.]])
        foot = np.array([[30.,180.],[31.,180.],[32.,180.]])
        def make(legs):
            return proposals(p,0,[],[(0,2)],uv,foot,np.array([False,True,True]),
                             None,np.zeros(3),legs)
        self.assertEqual(make([])[0]['A_beam'],1)
        self.assertLess(make([])[0]['B'],.55)
        legs = [(13,np.array([0.,100.,1.]),np.ones(3),None)]
        q = make(legs)[0]
        self.assertEqual(q['B_beam'],2)
        self.assertEqual(q['C'],q['B'])

    def test_reference_denominators(self):
        group = [dict(L8_label=k,known=int(k!='unknown'),strict=set(),L8=b)
                 for b,k in enumerate(['reject','unknown','Sofa','Table','Person','Chair'])]
        row = summarize('synthetic',group,'L8')
        self.assertEqual((row['accepted'],row['labeled'],row['furniture'],row['person_pct']),(5,4,3,25.))


if __name__=='__main__':
    unittest.main()
