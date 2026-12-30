"""Tests of causal motion filtering without development labels."""
import unittest
import numpy as np
from semantic_w_policy import ARMS,filter_motion,complete


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((1,32,17,4),np.float32)
        self.x[:,:,[5,6,11,12],2:]=1.
        self.m=np.zeros((1,32,5),np.float32)
        self.m[...,3:]=[.5,1]
        self.m[0,8,1]=60/720
        self.x[0,8:,:,1]=-60/360

    def test_intervention(self):
        before=self.m.copy()
        for arm in ARMS:
            out,f=filter_motion(arm,self.x,self.m)
            np.testing.assert_array_equal(out[...,2:],self.m[...,2:])
            self.assertEqual(f["conflict"][0],1)
            self.assertAlmostEqual(float(out[0,8,1]),60/720 if arm=="W0" else 0.,places=6)
        np.testing.assert_array_equal(before,self.m)

    def test_coherent(self):
        self.x[...,1]=0
        for arm in ARMS[2:]:
            out,flags=filter_motion(arm,self.x,self.m)
            self.assertFalse(flags["decay"][0])
            np.testing.assert_array_equal(out,self.m)

    def test_missing(self):
        for arm in ARMS[2:]:
            out,flags=filter_motion(arm,self.x*0,self.m)
            self.assertFalse(flags["conflict"][0])
            np.testing.assert_array_equal(out,self.m)

    def test_no_gap_bridge(self):
        self.m[:,7,4]=0
        for arm in ARMS:
            out,flags=filter_motion(arm,self.x,self.m)
            self.assertEqual(flags["large"][0],0)
            np.testing.assert_array_equal(out,self.m)

    def test_preserve_recent_and_protect_motion(self):
        self.m[0,9:,0]=1/1280
        a,f=filter_motion("W4",self.x,self.m)
        self.assertTrue(f["decay"][0])
        self.assertLess(a[0,10,0],self.m[0,10,0])
        np.testing.assert_array_equal(a[:,-4:],self.m[:,-4:])
        self.m[0,-4:,0]=8/1280
        _,f=filter_motion("W4",self.x,self.m)
        self.assertFalse(f["decay"][0])

    def test_decision(self):
        p=np.array([[0,0,0,1,2,-1]])
        b=dict(direct=np.array([1,-1,1,1,1,1]))
        flags=dict(guard=np.ones(6,bool))
        a=dict(gate=np.ones(6),swing=np.array([0,0,-1,0,0,0]))
        np.testing.assert_array_equal(complete("W5",p,b,flags,a),[[1,0,0,1,2,-1]])
        np.testing.assert_array_equal(complete("W4",p,b,flags,a),p)


if __name__=="__main__":
    unittest.main()
