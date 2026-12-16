"""Paired observations, no labels and no GPU required."""
import unittest
from copy import deepcopy

import numpy as np

from mot_crop_ablation import recover
from semantic2d_crop_ablation import audit, compare, near_duplicate, validate
from test_mot_crop_ablation import example


class SemanticCropTests(unittest.TestCase):
    def setUp(self):
        self.good = example(1, True)
        self.missing = example(2, False)
        self.entry = dict(id=2, shape=[124, 75, 3], reason="recovered", scores=[self.good["scores"]],
                          keypoints=[(np.array(self.good["keypoints"])-[12, 8]).tolist()], inference_ms=4.)
        self.image = np.zeros((360, 640, 3), np.uint8)
        self.f = dict(frame=1, rgb_ns=1712247401382238190)

    def test_filter_and_fixed_denominators(self):
        groups = recover([self.good, self.missing], [self.entry], self.image)
        report = list(audit(self.f, groups, [self.entry]))
        self.assertEqual(report[1]["decision"], "filtered")
        self.assertEqual(report[1]["rgb_ns"], self.f["rgb_ns"])
        rows = list(compare(report))
        self.assertEqual([r["track_rows"] for r in rows[:3]], [2, 2, 2])
        self.assertEqual([r["flagged_recoveries"] for r in rows[:3]], [0, 1, 0])
        self.assertEqual([r["recovered"] for r in rows[:3]], [0, 1, 0])

    def test_too_small_stays_in_denominator(self):
        small = dict(self.missing, box=[10., 15., 26., 52.])
        item = dict(id=2, reason="small_roi")
        groups = recover([small], [item], self.image)
        rows = list(compare(list(audit(self.f, groups, [item]))))
        self.assertEqual([r["missing_before"] for r in rows[:3]], [1, 1, 1])
        self.assertTrue(all(r["coverage_pct"] == 0 for r in rows))
        self.assertFalse(any(r["subset"] == "inferred" for r in rows))

    def test_mask_and_id_protection(self):
        crop = dict(self.good, track_id=2, source="crop")
        validate(self.missing, crop)
        for change in (dict(mask=[0]*17), dict(track_id=3), dict(box=[1, 3, 55, 60])):
            with self.assertRaises(ValueError):
                validate(self.missing, dict(crop, **change))
        with self.assertRaises(ValueError):
            validate(self.good, dict(self.good, source="crop"))

    def test_similarity_is_not_just_box_overlap(self):
        other = deepcopy(self.good)
        self.assertTrue(near_duplicate(self.good, other))
        for pt in other["keypoints"]:
            pt[1] += 12
        self.assertFalse(near_duplicate(self.good, other))
        self.assertFalse(near_duplicate(self.good, self.missing))


if __name__ == "__main__":
    unittest.main()
