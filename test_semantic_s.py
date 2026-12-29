"""Synthetic controls for S0–S5. No data downloads required."""
import unittest
import numpy as np
from semantic_s_policy import ARMS,smooth,gait,compensate,displacement,fuse
from semantic_three_way import decide


class TestS(unittest.TestCase):
    def setUp(self):
        self.f=np.arange(25)
        self.t=self.f*40000000
        self.ok=np.ones(25,bool)
        self.x=np.ones((25,17,4),np.float32)
        self.x[:,15,0]=np.sin(self.f*2*np.pi/25)*.2
        self.x[:,16,0]=-self.x[:,15,0]

    def test_jitter_causal(self):
        x=self.x
        x[2,15]=0
        self.ok[5]=False
        a=smooth(x,self.f,self.t,self.ok)
        np.testing.assert_array_equal(a[:8],smooth(x[:8],self.f[:8],self.t[:8],self.ok[:8]))
        np.testing.assert_array_equal(x[...,2:],a[...,2:])
        np.testing.assert_array_equal(x[2:4,15],a[2:4,15])
        np.testing.assert_array_equal(x[6],a[6])
        self.assertLess(a[1,15,0],x[1,15,0])

    def test_duplicate_and_padding(self):
        v=gait(self.x,self.f,self.t,self.ok)
        self.assertGreater(v[1],.9)
        self.assertGreater(v[3],0)
        np.testing.assert_allclose(v,gait(*(np.repeat(a,2,axis=0) for a in
                                         (self.x,self.f,self.t,self.ok))))
        self.x[:,16,0]=self.x[:,15,0]
        self.assertLess(gait(self.x,self.f,self.t,self.ok)[1],-.9)
        self.x[:,15]=0
        self.assertTrue(np.isnan(gait(self.x,self.f,self.t,self.ok)).all())

    def test_motion(self):
        b=np.array([0,0,60,120])+self.f[:,None]*[3,1,3,1]
        v=np.tile([3.,1.,20],(25,1))
        a,q=compensate(b,self.f,v)
        np.testing.assert_allclose(np.diff(a,axis=0),0.)
        self.assertEqual(q,1.)
        np.testing.assert_array_equal(compensate(b,self.f,v*0)[0],b)

    def test_laser(self):
        pos=np.c_[self.t/1e9,np.ones(25)]
        pos[10]+=30
        r=displacement(pos,self.t,self.ok)
        self.assertAlmostEqual(np.expm1(r[0]),1.)
        np.testing.assert_allclose(r,displacement(pos+40,self.t,self.ok),atol=1e-6)
        self.assertTrue(np.isnan(displacement(pos,self.t*0,self.ok)).all())

    def test_fallback_and_sitting(self):
        base=np.array([[0,1,2,-1]])
        u=np.ones(4)
        nan=u*np.nan
        coef=[1.,1.,1.,1.]
        expected=decide(base,u,-u,.25*u,coef)[-1]
        for arm in ARMS:
            pred,_=fuse(arm,(base,u),(base,u),-u,.25*u,u,-u,nan,nan,coef)
            np.testing.assert_array_equal(pred,expected)
        # A close Sitting win can change. No hard lock on previous predictions.
        pred,_=fuse("S3",(base,u*0),(base,u*0),u,0*u,u,u,u*3,nan,coef)
        self.assertEqual(pred[0,2],1)
        self.assertEqual(pred[0,3],-1)

    def test_exploratory_control(self):
        from report_semantic_s import restricted
        original=np.array([0,1,-1,2,2,0,1])
        alternative=np.array([1,0,0,0,1,2,2])
        np.testing.assert_array_equal(restricted(original,alternative),[1,0,-1,2,2,0,1])


if __name__=="__main__":
    unittest.main()
