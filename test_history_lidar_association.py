"""Fast tests for causal history and uncertainty-aware geometry."""
import unittest
import numpy as np
from history_lidar_association import history_prediction,visual_observation,compatibility,track_cluster_matches


class Geometry(unittest.TestCase):
    def setUp(self):
        self.meta={'width':1280,'height':720,'camera_fov':1.1,'camera_position':[0.,-5.,1.25],'camera_rotation_matrix':[0.,-1.,0.,1.,0.,0.,0.,0.,1.]}

    def test_causal_prediction(self):
        samples=[(f,np.array([f/25.,0.]),200.) for f in range(1,8)]
        a=history_prediction(samples,8,25)
        b=history_prediction(samples+[(8,np.array([100.,100.]),200.),(9,np.array([100.,100.]),200.)],8,25)
        np.testing.assert_allclose(a['position'],[8/25.,0.]); np.testing.assert_allclose(a['position'],b['position'])
        self.assertIsNone(history_prediction(samples,25,25))

    def test_increasing_truncation_reduces_certainty(self):
        b=np.array([550.,350.,690.,580.]); a=visual_observation(b,.35,230.,self.meta); c=visual_observation(b,.35,450.,self.meta)
        self.assertIsNotNone(a); self.assertGreater(a[2],c[2]); self.assertLess(np.trace(a[1]),np.trace(c[1]))
        self.assertGreater(compatibility(a,a[0],.2)[0],compatibility(a,a[0]+np.array([3.,0.]),.2)[0])

    def test_unique_cluster_reservation(self):
        c=[{'center':np.array([0.,0.])},{'center':np.array([4.,0.])}]
        matches,_=track_cluster_matches([np.array([.1,0.]),np.array([.2,0.])],c,.8)
        self.assertEqual(matches,{0:0})
        self.assertEqual(track_cluster_matches([None],[],.8)[0],{})


if __name__=='__main__': unittest.main()
