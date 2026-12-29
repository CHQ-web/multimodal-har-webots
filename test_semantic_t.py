"""Synthetic controls for class protection, group isolation and missing evidence."""
import unittest
from unittest.mock import patch
import numpy as np
from semantic_t_policy import ARMS,choose,train_gate,quality
from semantic_three_way import decide
from rise_features import fit


class TestT(unittest.TestCase):
    def setUp(self):
        self.base=np.array([[0,1,2,-1]])
        self.u=np.ones(4)
        self.zero=self.u*0

    def call(self,arm,swing,sit,gate,laser=0,radar=.5):
        return choose(arm,self.base,self.zero,self.zero,self.u*laser,[1,1,1,1],
                      self.u*swing,np.array([sit]),self.u*gate,self.u*radar)

    def test_reference(self):
        z=self.zero
        expected=decide(self.base,z,z,z,[1]*4)[-1]
        np.testing.assert_array_equal(self.call("T0",2,self.u,.99),expected)

    def test_protection(self):
        for score in (-3,3):
            p=self.call("T2",score,self.zero,.5)
            np.testing.assert_array_equal(p==2,self.base==2)
            self.assertEqual(p[0,3],-1)
        for arm in ARMS[3:]:
            p=self.call(arm,3,[1,-1,-1,1],1)
            np.testing.assert_array_equal(p,[[2,1,1,-1]])

    def test_neutral_weights(self):
        for cue in (0,-2,2):
            for laser in (-1,0,1):
                a,b,c=[self.call(k,cue,-self.u,.5,laser) for k in ARMS[3:]]
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(a,c)
        self.assertNotEqual(self.call("T4",2,-self.u,.1)[0,0],self.call("T4",2,-self.u,.9)[0,0])
        self.assertNotEqual(self.call("T5",0,-self.u,.5,.8,.95)[0,0],self.call("T4",0,-self.u,.5,.8)[0,0])

    def test_quality_counts_unique_frames(self):
        x=np.ones((4,17,4))
        x[2,15]=0.
        a=quality(x,np.arange(4),np.ones(4,bool))
        b=quality(x[[0,0,1,2,3]],np.array([0,0,1,2,3]),np.ones(5,bool))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0],.75)

    def test_fit_excludes_track(self):
        rng=np.random.default_rng(42)
        tracks=np.repeat(np.arange(12),5)
        y=np.repeat(np.arange(12)%2,5)
        x=rng.normal(size=(60,5))
        x[:,0]+=y
        bank=dict(support=rng.random((60,2)),swing=x)
        with patch("semantic_t_policy.fit",wraps=fit) as fn:
            train_gate("gait",x,bank,y,tracks)
            for tid,call in enumerate(fn.call_args_list[:12]):
                self.assertNotIn(tid,call.args[2][:,1])
                self.assertEqual(len(call.args[0]),55)


if __name__=="__main__":
    unittest.main()
