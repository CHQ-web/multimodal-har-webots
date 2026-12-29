"""Small synthetic checks, no experiment data needed."""
import unittest
import numpy as np
from semantic_r_policy import risk_sequence,fuse
from semantic_three_way import decide


class RTests(unittest.TestCase):
    def setUp(self):
        self.x=np.ones((6,17,4),np.float32)
        self.x[1:,0,:3]=.3
        self.x[1:,1]=0
        self.h=[dict(threshold=0,head=dict(mu=[0]*8,sd=[1]*8,beta=[1]+[0]*8))]

    def seq(self,x,f=None,take=None):
        if f is None:
            f=np.arange(len(x))
        if take is None:
            take=np.ones(len(x))
        return risk_sequence(x,f,f*40000000,np.zeros(len(x)),take,self.h)

    def test_prefix(self):
        for a,b in zip(self.seq(self.x),self.seq(self.x[:3])):
            np.testing.assert_array_equal(a[:3],b)

    def test_memory(self):
        _,_,held,edits=self.seq(self.x)
        self.assertEqual(edits[0],0)
        self.assertGreater(held[1,0,0],.3)
        np.testing.assert_array_equal(held[...,2:],self.x[...,2:])
        np.testing.assert_array_equal(held[:,1],self.x[:,1])
        self.h[0]["threshold"]=2
        np.testing.assert_array_equal(self.seq(self.x)[2],self.x)

    def test_reset_and_duplicate(self):
        _,_,held,edits=self.seq(self.x,np.array([0,1,1,4,5,6]))
        np.testing.assert_array_equal(held[1],held[2])
        self.assertEqual(list(edits),[0,1,0,0,0,0])
        self.assertEqual(self.seq(self.x,take=[1,0,1,1,1,1])[3].sum(),0)

    def test_fallback(self):
        base=np.array([[0,1,2,-1]])
        u=np.ones(4)
        nan=u*np.nan
        coef=[1.,1.,1.,1.]
        args=base,u,-u,.1*u,coef,u,u
        np.testing.assert_array_equal(fuse("R0",*args,u,u),decide(*args[:5])[-1])
        np.testing.assert_array_equal(fuse("R4",*args,nan,nan),fuse("R2",*args,u,u))
        d={}
        result=fuse("R5",*args,np.array([1,np.nan,9,np.nan]),np.array([-2,-2,-2,np.nan]),audit=d)
        np.testing.assert_allclose(d["laser"],[1,-2,3,.1])
        self.assertEqual(result[0,-1],-1)


if __name__=="__main__":
    unittest.main()
