"""Small controls that do not require model weights or personal data."""
import unittest
from unittest.mock import patch
import numpy as np
from diagnose_xrf_f import describe
from report_xrf_f import paired

from unittest.mock import Mock
with patch.dict("sys.modules", {"data": Mock(), "reference_loader": Mock()}):
    from ost_xrf_f.eval import cases, mirror


class TestProbes(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(13)
        self.x=rng.random((4,32,17,4),dtype=np.float32)
        self.m=rng.random((4,32,5),dtype=np.float32)
        self.x[...,3]=1
        self.m[...,4]=1

    def test_mirror(self):
        x,m=mirror(self.x,self.m)
        np.testing.assert_array_equal(x[:,:,15,0],-self.x[:,:,16,0])
        np.testing.assert_array_equal(m[:,:,1:],self.m[:,:,1:])
        a,b=mirror(x,m)
        np.testing.assert_array_equal(a,self.x)
        np.testing.assert_array_equal(b,self.m)

    def test_no_cross_talk(self):
        x,m=self.x,self.m
        z={k:(a,b) for k,a,b in cases(x,m,x*.5,m*.5,(x,m),(x,m),x,m)}
        self.assertEqual(len(z),32)
        for name in ("h_90","validation_h_90","tracked_h"):
            a,b=z[name]
            np.testing.assert_array_equal(a,x)
            np.testing.assert_array_equal(b[:,:,[0,1,2,4]],m[:,:,[0,1,2,4]])
            np.testing.assert_allclose(b[:,:,3],m[:,:,3]*(.5 if name=="tracked_h" else .9))

    def test_missing_joints(self):
        self.x[0,:,11,3]=0
        counts={r["feature"]:r["n"] for r in describe("synthetic",self.x,self.m)}
        self.assertEqual(counts["hip_knee_drop"],3)
        self.assertEqual(counts["ankle_knee_drop"],4)

    def test_person_level(self):
        r=paired(np.array([True,False,True]),np.array([False,True,False]),np.array([1,1,2]))
        self.assertEqual((r["people_tied"],r["people_down"],r["gained"],r["lost"]),(1,1,1,2))


if __name__=="__main__":
    unittest.main()
