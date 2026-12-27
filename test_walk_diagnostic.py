import unittest
import numpy as np
from walk_diagnostic import distance, ego, gait, track_speed
from audit_walk_diagnostic import narrow


class DiagnosticChecks(unittest.TestCase):
    def test_drop_missing_ankle(self):
        p = np.zeros((6,17,4))
        p[:,:,3] = 1
        p[:4,16,3] = 0
        g = gait(p)
        self.assertEqual(g['ankle_pairs'], 2)
        self.assertIsNone(g['ankle_span'])

    def test_distance_is_clamped_to_shank(self):
        xy = np.zeros((17,2))
        xy[15,1] = 4
        p = dict(mask=np.isin(np.arange(17),[13,15]),keypoints=xy)
        self.assertEqual(distance(p,[3,8]), (5.,13))
        self.assertEqual(distance(p,[2,2]), (2.,13))
        p['mask'][15] = False
        self.assertEqual(distance(p,[0,0])[1], -1)

    def test_odom_clock(self):
        v = np.zeros((4,7))
        v[:,0] = np.arange(4)*.1
        v[:,6] = 1
        t = np.arange(4)*40_000_000
        od = dict(times=t,values=v)
        self.assertAlmostEqual(ego(od,t)['base_path_m'],.3)
        with self.assertRaises(ValueError):
            ego(od,t+100_000_000)

    def test_motion(self):
        t = np.arange(6)*100_000_000
        pos = np.column_stack([np.arange(6)*.1,np.zeros(6)])
        self.assertAlmostEqual(track_speed(t,pos),1.)
        self.assertAlmostEqual(track_speed(t,pos*0),0.)
        with self.assertRaises(ValueError):
            track_speed(t[:2],pos[:2])

    def test_width_insufficient_support(self):
        r = [dict(stamp_ns=i*100_000_000,width_m=w,x=0,y=0)
             for i,w in enumerate((.2,.4,.1))]
        self.assertEqual(narrow(r,{}),(2,.2,None))
        self.assertEqual(narrow(r,{},.01),(0,0.,None))


if __name__ == "__main__":
    unittest.main()
