"""Clock and review coverage checks with small synthetic tracks."""
import unittest

import numpy as np

from visualize_semantic2d_abc import csv_row, plan


class VideoClockTests(unittest.TestCase):
    def setUp(self):
        self.us = np.array([0, 65000, 132001, 264005, 330000, 460002, 700000, 1600001, 2300000])
        self.data = []
        self.events = {(2, 0): "filtered", (3, 0): "filtered",
                       (3, 4): "filtered", (8, 0): "filtered"}
        for i in range(len(self.us)):
            tracks = {k: dict(track_id=k, valid_joints=0, source="missing", box=[0, 0, 30, 80])
                      for k in (0, 4) if i not in (0, 6)}
            crops = {k: dict(t, source="crop", valid_joints=13) if (i, k) in self.events else t
                     for k, t in tracks.items()}
            self.data.append((tracks, crops, tracks))

    def test_full_keeps_variable_intervals_and_empty_frames(self):
        steps = plan("full", self.us, self.data, self.events, 15)
        self.assertEqual([s[0] for s in steps], self.us.tolist())
        self.assertEqual([s[1] for s in steps], list(range(len(self.us))))
        self.assertIsNone(steps[0][4])
        self.assertIsNone(steps[6][4])

    def test_slow_review_shows_both_ids_and_preserves_gaps(self):
        steps = plan("review", self.us, self.data, self.events, 15)
        self.assertEqual([s[4] for s in steps if s[1] == 3], [0, 4])
        self.assertEqual(steps[-1][2], 3)
        for a, b in zip(steps, steps[1:]):
            self.assertGreater(b[0], a[0])
            if a[2] == b[2]:
                self.assertEqual(b[0]-a[0], 2*(self.us[b[1]]-self.us[a[1]]))
        row = csv_row(steps[3], self.data[3], {"rgb_ns": "1712247401200000000"}, self.us[3])
        self.assertEqual(row[6:8], [0, "filtered"])
        self.assertEqual(row[-4:], [0, 13, 0, "0 4"])

    def test_missing_target_fails_review(self):
        with self.assertRaises(ValueError):
            plan("review", self.us, self.data, {(0, 1): "filtered"}, 15)


if __name__ == "__main__":
    unittest.main()
