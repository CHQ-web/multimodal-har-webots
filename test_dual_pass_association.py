"""Check the dual-pass fallback and exact low-only behavior."""
import unittest
from collections import defaultdict

from dual_pass_association import replay_dual
from history_lidar_association import replay


class DualPassTests(unittest.TestCase):
    def setUp(self):
        # Camera rotation maps its local +x axis to world +y.
        self.meta = {
            'frames': 20, 'fps': 25, 'width': 1280, 'height': 720,
            'camera_fov': 1.1, 'camera_position': [0., -5., 1.3],
            'camera_rotation_matrix': [0.,-1.,0.,1.,0.,0.,0.,0.,1.]
        }
        det = defaultdict(list)
        for f in range(1, 21):
            det[f] = [(.9, 500+f*2, 260, 610+f*2, 550),
                      (.85 if f%4 else .35, 620-f*2, 265, 730-f*2, 555)]
        self.data = (self.meta,det,{})

    def test_no_first_pass_matches_reference(self):
        expected, _, _, _ = replay(self.data,.1,.6,.3)
        actual, _ = replay_dual(self.data,.1,.6,.3,.8,0.,0.)
        self.assertEqual(expected, actual)

    def test_missing_scan_falls_back_to_history(self):
        h, _ = replay_dual(self.data,.1,.6,.3,.8,.6,0.)
        d, stats = replay_dual(self.data,.1,.6,.3,.8,.6,.3)
        self.assertEqual(h,d)
        self.assertEqual(stats.get('high_selected_lidar_matches',0),0)


if __name__ == '__main__':
    unittest.main()
