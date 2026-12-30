"""Synthetic isolation tests for the event 15 diagnostic."""
import unittest
import numpy as np
from event15_replay import alter,effects
from semantic_t_policy import choose
from semantic_s_policy import gait


class TestEvent15(unittest.TestCase):
    def setUp(self):
        self.x=np.ones((1,69,17,4))
        self.b=np.full((1,69,5),.001)
        self.b[0,[7,8,36,37],1]=[.1,-.1,-.2,.1]

    def test_boundary(self):
        x,b=alter("past_dy",self.x,self.b)
        np.testing.assert_array_equal(self.x,x)
        np.testing.assert_array_equal(b[:,37:],self.b[:,37:])
        np.testing.assert_array_equal(b[:,:,0],self.b[:,:,0])
        self.assertFalse(b[:,:37,1].any())
        self.assertEqual(self.b[0,36,1],-.2)

    def test_jumps(self):
        _,b=alter("jump_y",self.x,self.b)
        np.testing.assert_array_equal(np.where(b[0,:,1]==0)[0],[7,8,36])
        _,s=alter("slow_y",self.x,self.b)
        np.testing.assert_allclose((b+s)[:,:37,1],self.b[:,:37,1])

    def test_single_step(self):
        _,m=alter("mute_-24",self.x,self.b)
        np.testing.assert_array_equal(np.argwhere(m!=self.b),[[0,13,1]])

    def test_no_gait(self):
        x=np.zeros((32,17,4))
        x[[2,3,4,5,7],:,3]=1
        f=np.arange(32)
        self.assertTrue(np.isnan(gait(x,f,40000000*f,np.ones(32,bool))).all())

    def test_decomposition(self):
        base=np.array([[1,0,2],[0,1,0]])
        cam=np.array([-1.,0.,.4])
        post=np.array([.4,0.,1.])
        coef=np.array([1.4,.8,.6,.1])
        z=np.zeros(3)
        sit=np.array([[-1.,1.,-1.],[-1.,-1.,1.]])
        audit=dict(gate=cam*.1,swing=post)
        parts,margin=effects(base,post,cam,coef,audit)
        a=choose("T4",base,post,cam,z,coef,post,sit,audit["gate"],z)
        np.testing.assert_array_equal(a,np.where(sit>0,2,margin>0))
        self.assertFalse(parts[...,3].any())


if __name__=="__main__":
    unittest.main()
