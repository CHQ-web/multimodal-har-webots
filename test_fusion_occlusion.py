"""Test the second-round pairing, summaries and visibility semantics."""
import subprocess
import sys
import unittest
import numpy as np

from evaluate_fusion_occlusion import DOMAINS, TASK, summarize
from ost_occlusion.model import grid, outage


class FusionOutages(unittest.TestCase):
    def test_unchanged_input_outside_target(self):
        rng = np.random.default_rng(2026)
        x = rng.random((3,32,17,4), dtype=np.float32)
        m = rng.random((3,32,5), dtype=np.float32)
        x[...,3] = 1
        x[1,10,2,:] = 0
        m[...,4] = 1
        m[1,10:12,4] = 0
        for src, pos, frames in grid():
            z,b,start = outage(x,m,src,pos,frames)
            expected_x, expected_m = x.copy(), m.copy()
            if frames:
                left = 16-frames//2 if pos=="middle" else 32-frames
                self.assertEqual(left,start)
                for t in range(left,left+frames):
                    if src in ("pose","both"):
                        expected_x[:,t] = 0
                    if src=="upper":
                        expected_x[:,t,:11] = 0
                    if src=="lower":
                        expected_x[:,t,11:] = 0
                    if src in ("box","both"):
                        expected_m[:,t] = 0
                if src in ("box","both") and pos=="middle":
                    expected_m[:,left+frames,:2] = 0
            np.testing.assert_array_equal(z,expected_x)
            np.testing.assert_array_equal(b,expected_m)

    def test_paired_outage_mean_excludes_clean(self):
        data = []
        for domain in DOMAINS:
            for arm,f in zip("ABCD",(.6,.65,.8,.75)):
                for src,pos,n in grid():
                    data.append(dict(domain=domain,model=arm,source=src,position=pos,frames=n,
                                macro_f1=f if n else .95,accuracy=f,subject_accuracy=f,
                                Walking_f1=f, Standing_f1=f, Sitting_f1=f,input_sha256="match"))
        summary, effects = summarize(data)
        self.assertEqual(len(summary),72)
        self.assertEqual(len(effects),93)
        self.assertEqual([r["n"] for r in summary[:6]],[30,6,6,6,6,6])
        self.assertAlmostEqual(summary[0]["macro_f1"],.6)
        self.assertAlmostEqual(summary[0]["drop_pp"],35.)
        self.assertAlmostEqual(effects[1]["C_minus_A_pp"],20.)
        self.assertAlmostEqual(effects[1]["interaction_pp"],-10.)
        data[3]["input_sha256"]="wrong"
        with self.assertRaises(ValueError):
            summarize(data)

    def test_reject_test_data(self):
        result = subprocess.run([sys.executable,"-B",str(TASK / "eval.py"),"--mode","full",
                                 "--split","test"], capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn("--split",result.stderr)


if __name__=="__main__":
    unittest.main()
