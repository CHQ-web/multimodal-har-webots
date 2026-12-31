"""Synthetic fixtures. No dataset or GPU needed."""
import unittest
import numpy as np
from semantic_y_policy import replay,recoveries


class Recovery(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((20,17,4),np.float32)
        self.x[...,2:]=1
        self.x[4:12]=0
        self.m=np.zeros((20,5))
        self.m[:,3:]=1
        self.tid=np.ones(20,int)
        self.seg=self.tid.copy()
        self.raw=np.ones((2,20),int)
        self.raw[0,12:16]=0
        self.raw[1,13:16]=0

    def apply(self,n=20):
        return replay(self.raw[:,:n],self.x[:n],self.m[:n],self.tid[:n],self.seg[:n])[0]

    def test_fixed_only(self):
        p=self.apply()
        np.testing.assert_array_equal(p[0],self.raw)
        np.testing.assert_array_equal(p[1,:,12:15],[[1,1,0],[1,1,0]])
        for i in range(2,6):
            np.testing.assert_array_equal(p[i],self.raw)

    def test_quality(self):
        self.x[12,:,2]=.5
        np.testing.assert_array_equal(self.apply()[:,0,12],[0,1,1,0,1,1])

    def test_geometry_and_walk_release(self):
        self.x[12,:,1]=.1
        np.testing.assert_array_equal(self.apply()[:,0,12],[0,1,0,1,1,1])
        self.m[10:14,0]=.02
        np.testing.assert_array_equal(self.apply()[:,0,12],[0,1,0,1,1,0])

    def test_breaks_and_missing_output(self):
        for arr in (self.tid,self.seg,self.m[:,4]):
            arr[7]=0
            self.assertFalse(recoveries(self.x,self.m,self.tid,self.seg))
            arr[7]=1
        self.raw[0,10]=-1
        self.raw[1,12]=2
        for p in self.apply():
            np.testing.assert_array_equal(p,self.raw)

    def test_causal_prefix(self):
        self.x[12,:,2]=.4
        p=self.apply()
        for n in range(1,21):
            np.testing.assert_array_equal(self.apply(n),p[:,:,:n])

    def test_never_bridge_long_gap_or_one_bad_frame(self):
        self.x[:]=0
        self.x[[0,18]]=1
        self.assertFalse(recoveries(self.x,self.m,self.tid,self.seg))
        self.x[:]=1
        self.x[11]=0
        self.assertFalse(recoveries(self.x,self.m,self.tid,self.seg))


if __name__=="__main__":
    unittest.main()
