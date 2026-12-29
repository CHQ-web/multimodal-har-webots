import unittest
import numpy as np
from semantic_visual_extract import transform, ARMS
from visual_dependency_metrics import native, jitter, pose_metrics, joint_metrics


class VisualChecks(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(33).integers(0,256,(32,64,3),dtype=np.uint8)
        self.z = dict(frame=np.array([[1,1,2,3,4,4]]), scene=["F4"], track_id=[9],
                      rgb_ns=np.array([[1,1,65,134,200,200]])*1_000_000)
        self.x = np.ones((1,6,17,4),np.float32)
        self.x[...,0] = self.z["rgb_ns"][...,None]/1e9

    def test_variants(self):
        original = self.image.copy()
        for arm in ARMS:
            out = transform(self.image,arm)
            self.assertEqual(out.dtype,np.uint8)
            self.assertEqual(out.shape,self.image.shape)
            self.assertEqual(np.array_equal(out,original),arm=="V0")
            np.testing.assert_array_equal(out,transform(self.image,arm))
        np.testing.assert_array_equal(self.image,original)
        with self.assertRaises(ValueError):
            transform(self.image,"V8")

    def test_photometry(self):
        gray = transform(self.image,"V1")
        np.testing.assert_array_equal(gray[:,:,0],gray[:,:,2])
        self.assertLess(transform(self.image,"V2").mean(),self.image.mean())
        self.assertLess(transform(self.image,"V3").std(),self.image.std())
        self.assertGreater(transform(self.image,"V6").mean(),self.image.mean())
        self.assertLess(transform(self.image,"V5").std(),self.image.std())

    def test_native_id(self):
        z = dict(frame=np.tile(self.z["frame"],(4,1)),scene=["F4","F4","F4","F8"],track_id=[1,1,2,1])
        self.assertEqual(native(z).sum(),12)

    def test_common_triples(self):
        ok = self.x[...,3]>.5
        ok[0,2,4] = False
        e = jitter(self.x,self.z,ok)
        self.assertEqual(np.isfinite(e).sum(),32)
        self.assertLess(np.nanmax(e),1e-5)
        self.x[0,2,3,0] += .1
        self.assertAlmostEqual(jitter(self.x,self.z,ok)[0,2,3],10,places=4)
        self.z["rgb_ns"][0,3:] += 200_000_000
        self.assertFalse(np.isfinite(jitter(self.x,self.z,ok)).any())

    def test_missing_and_recovery(self):
        v = self.x.copy()
        v[0,2,15:] = 0
        use = native(self.z)
        full = v[...,3]>.5
        full[0,3] = False
        crop = np.zeros_like(use)
        crop[0,3] = True
        m = pose_metrics(v,full,crop,use,jitter(v,self.z,v[...,3]>.5))
        self.assertEqual(m["ankle"],.75)
        self.assertEqual(m["full_pose"],.75)
        self.assertEqual(m["pose"],1)
        self.assertEqual(m["confidence_visible"],1)
        self.assertLess(m["confidence_zero"],1)
        self.assertEqual(list(joint_metrics(v,self.x,use))[16]["lost"],1)
        with self.assertRaises(ValueError):
            pose_metrics(v,full,~crop,use,jitter(v,self.z,v[...,3]>.5))


if __name__=="__main__":
    unittest.main()
