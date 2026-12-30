"""Synthetic causal release checks independent of human annotations."""
import unittest
import numpy as np
from semantic_u_policy import features,decide,ARMS
from transition_metrics import confirm


class TestU(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((5,32,17,4),dtype=np.float32)
        self.x[...,2:]=1
        self.x[:,:,11:13,1]=-.1
        self.x[:,:,13:15,1]=.1
        self.x[:,:,15:17,1]=.4
        self.m=np.zeros((5,32,5))
        self.m[...,3:]=[.5,1]
        self.raw=np.array([[2,0,1,-1,2]])
        self.n5=np.array([[1,0,1,-1,1]])
        self.sit=np.ones_like(self.raw)
        self.b=features(self.x,self.m)
        self.heads={k:dict(mu=[0]*v.shape[1],sd=[1]*v.shape[1],beta=[3]+[0]*v.shape[1])
                    for k,v in self.b.items() if v.ndim==2}

    def test_release_only_sitting(self):
        self.m[:,:,1]=-.01
        b=features(self.x,self.m)
        self.assertAlmostEqual(b["hip"][0,2],.5)
        for arm in ARMS[1:]:
            v=decide(arm,self.raw,self.n5,self.sit,b,self.heads)
            np.testing.assert_array_equal(v,[[1,0,1,-1,1]])
        np.testing.assert_array_equal(decide("U0",self.raw,self.n5,self.sit,b,self.heads),self.raw)

    def test_missing_hip(self):
        self.x[:,-6:]=0
        b=features(self.x,self.m)
        for arm in ARMS:
            np.testing.assert_array_equal(decide(arm,self.raw,self.n5,self.sit,b,self.heads),self.raw)

    def test_static_veto(self):
        self.assertTrue(np.allclose(self.b["knee"][:,1],1.))
        np.testing.assert_array_equal(decide("U5",self.raw,self.n5,self.sit,self.b,self.heads),self.raw)

    def test_gap_not_bridged(self):
        self.m[:,24,4]=0
        self.m[:,25,1]=-.25
        self.assertAlmostEqual(features(self.x,self.m)["hip"][0,2],0.)

    def test_300ms_grid(self):
        self.assertEqual(40*confirm([2]*5+[1]*27,1,32),280)
        self.assertEqual(40*confirm([2]*6+[1]*26,1,32),320)
        self.assertEqual(40*confirm([2]*32,1,32),1280)


if __name__=="__main__":
    unittest.main()
