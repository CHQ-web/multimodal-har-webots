"""Check independent-control conventions without accessing the ROS data."""
import unittest

import numpy as np

from semantic2d_controls import controls, metrics, HEIGHT


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.labels = [dict(frame="1", beam="0", u="300", v="240")]
        self.pairs = [{}, dict(rgb_index="1", scan_index="0", low_motion="1")]
        self.scan = dict(beams=1, range_min=.01, range_max=60.,
                         angle_min=0., angle_increment=.01)

    def sample(self, split=1, stride=10, r=3.):
        return controls(self.labels, self.pairs, self.scan, split, stride,
                        np.array([[r]]), np.array([[True]]))

    def test_contact(self):
        xyz, pixel, scan = self.sample()
        np.testing.assert_allclose(xyz, [[3., 0., -HEIGHT]])
        np.testing.assert_array_equal(pixel, [[300, 240]])
        self.assertEqual(scan, [0])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            self.sample(split=2)
        with self.assertRaises(ValueError):
            self.sample(stride=1)
        self.labels *= 2
        with self.assertRaises(ValueError):
            self.sample()

    def test_missing_data(self):
        with self.assertRaises(ValueError):
            self.sample(r=60.)
        self.pairs[1]["scan_index"] = "-1"
        with self.assertRaises(ValueError):
            self.sample()

    def test_keep_offscreen_and_sign(self):
        m = metrics(np.array([[3., 4.], [-6., -8.]]), np.zeros((2, 2)))
        self.assertEqual((m["n"], m["in_image"], m["within_5px"]), (2, 1, 1))
        self.assertEqual(m["signed_mean_du_dv_px"], [-1.5, -2.])
        self.assertAlmostEqual(m["rmse_px"], np.sqrt(62.5))
        with self.assertRaises(ValueError):
            metrics(np.array([[np.nan, 4.]]), np.zeros((1, 2)))


if __name__ == "__main__":
    unittest.main()
