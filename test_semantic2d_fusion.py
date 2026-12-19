import unittest

import numpy as np

from ost_semantic2d.model import calibrate, match, timings


class TestAssociation(unittest.TestCase):
    def test_blocked(self):
        delta = np.array([[5, 80], [1, 23], [2, 12], [3, 6], [4, 8], [2, 1]])
        cv, _ = calibrate(np.array([1, 1, 2, 3, 4, 5]), np.array(list("ABACCD")), delta)
        self.assertEqual(cv[0], -4)  # C contributes one vote of 7, D contributes 1
        with self.assertRaises(ValueError):
            calibrate(np.ones(6), np.arange(6), delta)

    def test_scan_end_and_arrival(self):
        ms = lambda x: np.array(x, dtype=np.int64)*1_000_000
        live, near, _ = timings(ms([12, 38, 50, 51, 160]), ms([13, 39, 51, 58, 163]),
                                ms([0, 25, 50]), ms([15, 53, 70]), 18_000_000)
        self.assertEqual(live.tolist(), [-1, 0, 0, 1, -1])
        self.assertEqual(near.tolist(), [0, 1, 2, 2, -1])

    def test_ambiguity_and_rejection(self):
        boxes = np.array([[20, 0, 60, 90]])
        c = np.array([[0, 4, 2, 4, 4, 0, 40, 70, 40, 90]], float)
        self.assertEqual(match(boxes, c)[0][0], "accepted")
        self.assertEqual(match(boxes, c, dx=80)[0][0], "no_candidate")
        self.assertEqual(match(boxes, np.vstack((c, c)))[0][0], "ambiguous")
        result = match(np.vstack((boxes, boxes)), c)
        self.assertCountEqual([r[0] for r in result], ["conflict_or_cost", "ambiguous"])
        self.assertEqual(match(np.array([[20, 63, 60, 90]]), c)[0][0], "small_or_cut")
        self.assertEqual(match(boxes, c[:0])[0][0], "no_candidate")


if __name__ == "__main__":
    unittest.main()
