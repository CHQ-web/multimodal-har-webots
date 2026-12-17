"""Small offline regression checks. No checkpoints, test subjects or GPUs required."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ost_safer.data import masks
from real_data import table
from replay_ost_safer import TASK, compare, summarize


class ReplayTests(unittest.TestCase):
    def test_validation_only(self):
        r = subprocess.run([sys.executable, "-B", str(TASK/"eval.py"), "--mode", "full",
                            "--split", "test"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--split", r.stderr)

    def test_mask_pairing(self):
        x = np.ones((4,32,17,4), dtype=np.float32)
        x[..., 1, :] = 0
        old = x.copy()
        prev = {}
        for p, seed, z, missing in masks(x):
            removed = z[..., 3] == 0
            self.assertEqual(removed.sum(), 128 + round(2048*p/100))
            self.assertAlmostEqual(missing, removed.mean()*100)
            self.assertFalse(z[removed].any())
            if seed in prev:
                self.assertTrue(removed[prev[seed]].all())
            prev[seed] = removed
        np.testing.assert_array_equal(x, old)
        self.assertEqual(len(prev), 5)

    def test_bad_grid(self):
        with self.assertRaisesRegex(ValueError, "permutation"):
            summarize([])

    def test_comparison_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"runs.csv"
            row = dict(model="A", accuracy=.9)
            table(f, [row], list(row))
            self.assertEqual(compare(f, [row], ("model",), 1e-12)["max_abs_error"], 0.)
            for rows in ([], [row,row], [dict(row, accuracy=.91)], [dict(row, accuracy=float("nan"))]):
                with self.assertRaises(ValueError):
                    compare(f, rows, ("model",), 1e-12)


if __name__ == "__main__":
    unittest.main()
