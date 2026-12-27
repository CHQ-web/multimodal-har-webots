import unittest
import numpy as np
from standing_evidence import changes, smooth, residual, pair_flow, ARMS


class StandingChecks(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(9)*65_000_000
        self.x=np.zeros((9,17,4),np.float32)
        self.x[:,:,2:]=1
        self.b=np.tile(np.float32([3,4,43,144]),(9,1))
        self.flow=np.column_stack([np.arange(9)*2,np.zeros(9)])

    def test_jitter_with_uneven_sampling(self):
        clock=self.t.copy()
        clock[3]+=12_000_000
        xy=clock[:,None]*np.array([.2,.3])/1e9
        np.testing.assert_allclose(residual(xy,clock)[1:-1],0,atol=1e-8)
        clock[4:]+=220_000_000
        self.assertTrue(np.isnan(residual(xy,clock)[3:5]).all())

    def test_masks_and_no_invention(self):
        self.x[4,11:]=0
        self.x[3,13,0]=.1
        for arm in ARMS:
            x,b=changes(arm,self.x,self.b,self.t,self.flow)
            np.testing.assert_array_equal(x[...,2:],self.x[...,2:])
            np.testing.assert_array_equal(x[4,11:],0)
        x,_=changes("joints",self.x,self.b,self.t,self.flow)
        self.assertEqual(x[3,13,0],self.x[3,13,0])

    def test_camera_direction(self):
        moving=self.b+np.tile(self.flow,(1,2))
        _,b=changes("camera",self.x,moving,self.t,self.flow)
        np.testing.assert_allclose(b,self.b)
        _,b=changes("reverse",self.x,moving,self.t,self.flow)
        np.testing.assert_allclose(b-self.b,np.tile(2*self.flow,(1,2)))

    def test_box_smoothing_preserves_absolute_joints(self):
        self.b[4,3]+=16
        self.x[:,1,:2]=[.04,-.4]
        x,b=changes("boxes",self.x,self.b,self.t,self.flow)
        def pixel(q,r):
            return q[:,1,:2]*(r[:,3:4]-r[:,1:2])+(r[:,:2]+r[:,2:])/2
        np.testing.assert_allclose(pixel(x,b),pixel(self.x,self.b),atol=1e-5)
        self.assertEqual(b[4,3],152)

    def test_different_sway_proxies(self):
        self.x[:,:11,0]=np.arange(9)[:,None]*.01
        x,_=changes("sway",self.x,self.b,self.t,self.flow)
        np.testing.assert_allclose(x[:,5,0],.04,atol=1e-6)
        x,_=changes("hip_sway",self.x,self.b,self.t,self.flow)
        np.testing.assert_allclose(x,self.x)
        self.x[:,:,0]=.01*np.arange(9)[:,None]
        x,_=changes("joints",self.x,self.b,self.t,self.flow)
        np.testing.assert_allclose(x,self.x)

    def test_motion_with_no_texture(self):
        g=np.zeros((64,64),np.uint8)
        shift,n=pair_flow(g,g,[],[],np.array([4,4]))
        self.assertEqual(n,0)
        np.testing.assert_array_equal(shift,0)

    def test_no_gap_bridge(self):
        self.b[4:,0]=10
        self.t[4:]+=300_000_000
        np.testing.assert_array_equal(smooth(self.b,self.t,np.ones(9,bool)),self.b)


if __name__=="__main__":
    unittest.main()
