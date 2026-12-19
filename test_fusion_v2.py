import unittest

import numpy as np

from build_fusion_v2 import weight_vector
from load_fusion_v2 import DOMAINS, domain_class_weights
from ost_fusion.data import fingerprints, intersections
from ost_fusion.model import native_grid, require, parts
from ost_upfall.model import windows


class FusionTests(unittest.TestCase):
    def test_grid_is_causal_and_bounded(self):
        for n in (858, 965, 1127, 1145, 1500):
            g = native_grid(n)
            t = np.arange(len(g)) / 25
            self.assertTrue(np.all(g * 1500 <= np.arange(len(g)) * n))
            self.assertTrue(np.all(t - g * 60 / n < 60 / n))
            self.assertLessEqual(t[-1], (n - 1) * 60 / n)
            self.assertGreater(len(g) / 25, (n - 1) * 60 / n)
            self.assertTrue(np.isin(np.diff(g), [0, 1]).all())
        for bad in (0, 750, 1501):
            with self.assertRaises(ValueError):
                native_grid(bad)

    def test_identity_and_gap_after_resampling(self):
        seg = np.ones(32, np.int32)
        good = np.ones(32, bool)
        no = np.zeros(32, bool)
        self.assertEqual(windows(seg, good, no, no, 8)[0], 0)
        seg[-1] = 2
        self.assertEqual(windows(seg, good, no, no, 8)[0], 2)
        seg[-1] = 1
        good[2:6] = False
        self.assertEqual(windows(seg, good, no, no, 8)[0], 6)

    def test_duplicate_even_if_label_or_file_changed(self):
        x = np.ones((3, 32, 17, 4), np.float32)
        x[:, :, :, 0] = np.arange(3)[:, None, None]
        motion = np.ones((3, 32, 5), np.float32)
        motion[:, 0, :2] = 0
        d = dict(y=np.arange(3, dtype=np.int64), X=x, motion=motion, end=[31, 39, 47],
                 scene=["A"] * 3, subject=["s"], recording=["r"])
        first = fingerprints(d, require)
        d.update(scene=["B"] * 3, y=d["y"][::-1], subject=["z"], recording=["b"])
        motion[1, 1, 0] = 0
        overlap = intersections(first, fingerprints(d, require))
        self.assertEqual(overlap["window"], 0)
        self.assertEqual(overlap["skeleton"], 3)
        self.assertEqual(overlap["skeleton_motion"], 2)
        d["end"] = [31, 31, 47]
        with self.assertRaises(ValueError):
            fingerprints(d, require)

    def test_training_only_balance(self):
        y = np.array([0, 0, 1, 2, 0, 1, 2, 2, 2])
        source = np.repeat(DOMAINS, [4, 5])
        arrays = dict(train=dict(y=y, domain=source), validation=None)
        w = domain_class_weights(arrays)
        for domain in DOMAINS:
            for label in range(3):
                self.assertAlmostEqual(w[(source == domain) & (y == label)].sum(), len(y) / 6)
        np.testing.assert_allclose(np.bincount(y) * weight_vector(y), len(y) / 3)
        with self.assertRaises(ValueError):
            weight_vector(np.array([0, 1]))

    def test_no_test_partition(self):
        with self.assertRaises(ValueError):
            next(parts({"test_used": False}, "test", None, None))
        with self.assertRaises(ValueError):
            next(parts({"test_used": True}, "train", None, None))


if __name__ == "__main__":
    unittest.main()
