"""Small clock, isolation and motion fixtures. No data files or CUDA needed."""
import unittest
import numpy as np
from semantic_s_policy import gait
from semantic_aa_policy import samples,features,alternatives,restore,departure,LIMIT


class Gait(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(19).normal(0,.01,(32,17,4))
        self.x[...,2:]=1
        self.ok=np.ones(32,bool)
        self.t=np.arange(32)
        self.ns=self.t*40000000
        self.m=np.zeros((32,5))
        self.m[:,3:]=1

    def check_gap(self,n):
        self.x[31-n:31]=0
        return alternatives(self.x,self.t,self.ns,self.ok)

    def test_unchanged_at_240(self):
        gap,a,b=self.check_gap(5)
        original=gait(self.x,self.t,self.ns,self.ok)
        self.assertEqual(gap,LIMIT)
        np.testing.assert_array_equal(a,original)
        np.testing.assert_array_equal(b,original)
        self.assertTrue(np.isfinite(a).all())

    def test_split_after_return(self):
        gap,a,b=self.check_gap(8)
        self.assertEqual(gap,360000000)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.isnan(gait(self.x,self.t,self.ns,self.ok)).all())
        np.testing.assert_allclose(b,features(self.x,self.ns,np.arange(23),LIMIT))
        self.x[-1,15,0]+=1
        np.testing.assert_array_equal(b,self.check_gap(8)[2])

    def test_split_even_when_relaxed_fails(self):
        gap,a,b=self.check_gap(12)
        self.assertTrue(np.isnan(a).all())
        self.assertTrue(np.isfinite(b).all())

    def test_repeated_source(self):
        self.assertEqual(len(samples(self.x,self.t//2,self.ok)),16)
        self.assertTrue(np.isnan(alternatives(self.x,self.t//5,self.ns,self.ok)[1]).all())

    def test_short_support(self):
        self.x[:17]=0
        self.assertTrue(np.isnan(alternatives(self.x,self.t,self.ns,self.ok)[2]).all())

    def test_motion_veto(self):
        self.assertFalse(departure(self.x,self.m,self.t))
        self.m[-4:,0]=.02
        self.assertTrue(departure(self.x,self.m,self.t))
        self.m[-4:,0]=0
        self.x[-1,15,0]+=.5
        self.assertTrue(departure(self.x,self.m,self.t))


class Persistence(unittest.TestCase):
    def simulate(self,n=11,split=False,base=2):
        v=np.zeros(n)
        v[0]=base
        release=np.arange(n)==2
        ix=np.arange(n)
        return restore(v,np.ones(n),ix==0,np.full(n,360000000),release,
                       [ix[:2],ix[2:]] if split else [ix])

    def test_expiry_and_original_sign(self):
        z,age,stop=self.simulate()
        np.testing.assert_array_equal(z[0],[2]*5+[0]*6)
        self.assertTrue((np.diff(z[1,:9])<0).all())
        self.assertFalse(z[1,9:].any())
        self.assertFalse(z[2,2:].any())
        self.assertTrue(stop[2])
        neg=self.simulate(base=-2)[0]
        np.testing.assert_array_equal(neg[1],neg[2])

    def test_identity_reset(self):
        z,age,stop=self.simulate(split=True)
        self.assertFalse(z[:,2:].any())

    def test_only_previous_evidence(self):
        z=self.simulate()[0]
        for i in range(1,12):
            np.testing.assert_array_equal(self.simulate(i)[0],z[:,:i])

    def test_fresh_gait_resets_history(self):
        y=np.array([1.,0.,-2.,0.])
        z,age,_=restore(y,np.ones(4),y!=0,np.full(4,300000000),np.zeros(4,bool),[range(4)])
        np.testing.assert_array_equal(z[0],[1,1,-2,-2])
        np.testing.assert_array_equal(age,[0,1,0,1])


if __name__=="__main__":
    unittest.main()
