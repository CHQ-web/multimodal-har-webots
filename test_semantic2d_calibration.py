"""Small synthetic checks, no ROS installation or downloaded sequences required."""
import unittest

import numpy as np

import semantic2d_calibration as cal


class CalibrationTests(unittest.TestCase):
    def test_scan_end_arrival_and_max_age(self):
        base = 1_712_247_401_382_238_190
        starts = base + np.array([0, 25, 50], dtype=np.int64)
        arrivals = starts + 22
        rgb = base + np.array([17, 18, 43, 43, 68, 100, 101], dtype=np.int64)
        received = base + np.array([22, 22, 46, 47, 72, 102, 103], dtype=np.int64)
        result = cal.pair_scans(rgb, received, starts, arrivals, 18, 50)
        np.testing.assert_array_equal(result, [-1, 0, 0, 1, 2, 2, -1])
        with self.assertRaises(ValueError):
            cal.pair_scans(rgb, received, starts, arrivals[::-1], 18, 50)

    def test_frame_composition_and_cycle(self):
        s = np.sqrt(.5)
        tree = [
            dict(parent="base", child="mount", xyzw=[0, 0, s, s], xyz=[1, 2, 0]),
            dict(parent="mount", child="cam", xyzw=[0, 0, 0, 1], xyz=[1, 0, 0]),
            dict(parent="base", child="laser", xyzw=[0, 0, 0, 1], xyz=[2, 3, 0]),
        ]
        cam, path = cal.transform_to_root(tree, "cam")
        laser, _ = cal.transform_to_root(tree, "laser")
        self.assertEqual(path, ["cam", "mount", "base"])
        np.testing.assert_allclose((np.linalg.inv(cam) @ laser)[:, 3], [0, -1, 0, 1], atol=1e-12)
        tree[0]["parent"] = "cam"
        with self.assertRaises(ValueError):
            cal.transform_to_root(tree, "cam")

    def test_distortion_and_visibility(self):
        K = np.array([[100., 0, 320], [0, 100, 180], [0, 0, 1]])
        pts = np.array([[0., 0, 1], [.5, -.25, 1], [0, 0, -1], [4, 0, 1]])
        for lens in (None, np.zeros(5), cal.lens_table([0, 0, 0, 0])):
            uv = cal.project(pts, np.eye(4), K, lens)
            np.testing.assert_allclose(uv[:2], [[320, 180], [370, 155]])
            self.assertTrue(np.isnan(uv[2]).all())
            np.testing.assert_array_equal(cal.inside(uv, 640, 360), [True, True, False, False])
        with self.assertRaises(ValueError):
            cal.lens_table([0, 0, -1, 0])

    def test_range_jumps(self):
        r = np.array([2., 2., 5., 5., 1., 5., 5., 2., 2., 60.])
        np.testing.assert_array_equal(np.flatnonzero(cal.jump_ends(r, r < 60)), [1, 7])

    def test_candidate_keeps_camera_center(self):
        T = np.eye(4)
        T[:3, 3] = [.2, .1, -.3]
        up = np.array([0., -1., 0.])
        params = [.2, .01, 0, 0]
        candidate = cal.candidate_transform(T, up, params)
        np.testing.assert_allclose(candidate[:3, :3] @ up, cal.direction(params), atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(candidate)[:, 3], np.linalg.inv(T)[:, 3])


if __name__ == "__main__":
    unittest.main()
