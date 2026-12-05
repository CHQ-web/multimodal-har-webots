"""Deterministic mechanism tests, independent of experimental scenes."""
import unittest
import numpy as np
import supervision as sv
from trackers.utils.iou import IoU
from association_variants import SecondPassIoU
from webots_lidar_geometry import floor_intersection


class AssociationMechanisms(unittest.TestCase):
    def setUp(self):
        self.meta = {'width': 100, 'height': 100, 'camera_fov': 1.0, 'camera_position': [0, 0, 1.5], 'camera_rotation_matrix': np.eye(3).ravel().tolist()}
        self.low = np.array([[30, 20, 50, 75]], dtype=np.float32)
        self.high = np.array([[60, 20, 80, 75]], dtype=np.float32)
        self.tracks = np.array([[27, 20, 47, 75]], dtype=np.float32)
        self.det = sv.Detections(xyxy=np.concatenate((self.high, self.low)), confidence=np.array([.9, .3], dtype=np.float32))
        center = floor_intersection(self.low[0], self.meta)
        c = {'center': center + np.array([0.02, 0.02]), 'point_count': 3, 'span_m': .2}
        self.clusters = {1: [c], 2: [c]}

    def score(self, group, clusters):
        metric = SecondPassIoU(group, .05, .05, .8, self.meta, clusters)
        metric.begin(2, self.det)
        np.testing.assert_array_equal(metric.compute(self.tracks, self.high), IoU().compute(self.tracks, self.high))
        low = metric.compute(self.tracks, self.low)[0, 0]
        return low, metric

    def test_fusion_updates_low_pass_only(self):
        b, _ = self.score('B', self.clusters)
        c, cm = self.score('C', self.clusters)
        d, dm = self.score('D', self.clusters)
        self.assertLess(c, d)
        self.assertLess(d, b)
        self.assertEqual(cm.stats['nonzero_lidar_pairs'], 1)
        self.assertEqual(dm.stats['nonzero_lidar_pairs'], 1)

    def test_missing_observation_falls_back(self):
        b, _ = self.score('B', {})
        c, _ = self.score('C', {})
        d, _ = self.score('D', {})
        self.assertEqual(b, c)
        self.assertEqual(b, d)

    def test_no_temporal_support_gates_d(self):
        b, _ = self.score('B', self.clusters)
        d, dm = self.score('D', {2: self.clusters[2]})
        self.assertEqual(b, d)
        self.assertEqual(dm.stats['nonzero_lidar_pairs'], 0)


if __name__ == '__main__':
    unittest.main()
