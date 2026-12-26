import unittest
import numpy as np
from continuous_safer import Policy,videos
from continuous_metrics import metrics,truth,blocks,boundaries
from rise_stability import run


class TestContinuous(unittest.TestCase):
    def test_state_matches_reference(self):
        rng=np.random.default_rng(2026)
        for arm in ("N4","N5"):
            votes=rng.normal(1,2,(3000,3))
            votes[:,2]=rng.random(len(votes))>.2
            phase=rng.normal(size=len(votes))
            strong=rng.integers(0,2,len(votes))
            strong[::37]=2
            weak=rng.integers(0,2,len(votes))
            policy=Policy()
            pred=[policy.step(w,s,v,arm=="N5" and g>=0) for w,s,v,g in zip(weak,strong,votes,phase)]
            np.testing.assert_array_equal(pred,run(weak,strong,votes,phase,arm))

    def test_exclusions(self):
        y,seg=truth(np.arange(12)*40,[(0,280,0),(320,400,1),(400,480,2)])
        pred=np.array([0,1,1,1,2,-1,0,1,1,1,2,2])
        r=metrics(pred,y,seg,np.zeros(len(y)))
        self.assertEqual((r["annotated"],r["scored"],r["switches"],r["false_alarms"]),(11,10,2,1))
        self.assertEqual(r["longest_ms"],160)

    def test_reset(self):
        ids=np.array([2,2,-1,2,2,3,3])
        self.assertEqual([len(g) for g in blocks(ids>=0,ids)],[2,2,2])
        p=np.array([0]*4+[1]*3+[0]*29)
        e=list(boundaries(p,np.arange(36)*40,np.ones(36),[dict(start=160,stop=1440,new=1,old=2)]))[0]
        self.assertEqual((e["delay_ms"],e["walk_after"],e["complete"]),(80,1,1))


if __name__=="__main__":
    unittest.main()
