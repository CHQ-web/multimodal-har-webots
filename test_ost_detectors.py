import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from ost_detectors.model import match, metrics


class DetectionTests(unittest.TestCase):
    def test_duplicates_and_ignored(self):
        gt = np.array([[0,0,10,10,1,.4],[0,0,10,10,0,1],[20,20,40,40,0,1]],float)
        boxes = np.array([[0,0,10,10,.2],[0,0,10,10,.9],[20,20,40,40,.8]],float)
        h,f = match(boxes,gt)
        self.assertEqual(h[0,0],.9)
        self.assertEqual(f.tolist(),[.2])
        self.assertEqual(metrics(h,f,.5)["f1"],1.)
        self.assertAlmostEqual(metrics(h,f,.1)["f1"],2/3)

    def test_no_positives_frame(self):
        h,f = match(np.array([[0,1,5,7,.5]]),np.empty((0,6)))
        self.assertEqual(len(h),0)
        self.assertEqual(f.tolist(),[.5])

    def test_visibility_and_boundary(self):
        h,f = match(np.array([[0,0,5,100,.5]]),np.array([[0,0,10,100,1,.5],[40,40,45,45,1,.1]]))
        m = metrics(h,f,.5)
        self.assertEqual((m["gt"],m["tp"],m["small_gt"],m["lowvis_gt"]),(2,1,1,1))
        self.assertEqual(m["lowvis_recall"],0.)

    def test_reject_test(self):
        proc = subprocess.run([sys.executable,"-B",str(Path(__file__).parent/"ost_detectors/eval.py"),
                               "--split","test","--mode","full"],capture_output=True,text=True)
        self.assertEqual(proc.returncode,2)
        self.assertIn("--split",proc.stderr)


if __name__=="__main__":
    unittest.main()
