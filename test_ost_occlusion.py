"""Synthetic tests for paired outages and causally available evidence."""
import subprocess
import sys
import unittest

import numpy as np

from evaluate_ost_occlusion import SRC
from ost_occlusion.model import grid, hold, outage, reliability


class OutageTests(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((2,32,17,4),np.float32)
        self.m = np.ones((2,32,5),np.float32)
        self.x[...,0] = np.arange(32)[None,:,None]
        self.m[...,2] = np.arange(32)[None,:]+1

    def test_grid(self):
        self.assertEqual(len(set(grid())),31)
        for src, pos, length in grid():
            z, m, start = outage(self.x,self.m,src,pos,length)
            n = {"pose":17,"upper":11,"lower":6,"box":0,"both":17,"clean":0}[src]
            self.assertEqual((z[...,3]==0).sum(),2*length*n)
            self.assertEqual((m[...,4]==0).sum(),2*length*(src in ("box","both")))
            if pos=="tail":
                self.assertEqual(start+length,32)
            if pos=="middle":
                self.assertEqual(start*2+length,32)
            np.testing.assert_array_equal(z[:,:start], self.x[:,:start])
            np.testing.assert_array_equal(m[:,:start], self.m[:,:start])
        self.assertTrue(self.x[...,3].all() and self.m[...,4].all())

    def test_boundary_and_causal_hold(self):
        z,m,_ = outage(self.x,self.m,"both","middle",8)
        self.assertFalse(m[:,20,:2].any())
        np.testing.assert_array_equal(m[:,20,2:],self.m[:,20,2:])
        np.testing.assert_array_equal(m[:,21:],self.m[:,21:])
        a,b = hold(z,m)
        self.assertTrue((a[:,12:20,:,0]==11).all())
        self.assertTrue((b[:,12:20,2]==12).all())
        self.assertFalse(b[:,12:20,:2].any())
        self.assertFalse(b[:,12:20,4].any())
        z[:,20:] *= 9
        m[:,20:] *= 9
        c,d = hold(z,m)
        np.testing.assert_array_equal(c[:,:20],a[:,:20])
        np.testing.assert_array_equal(d[:,:20],b[:,:20])

    def test_partial_hold(self):
        z,m,_ = outage(self.x,self.m,"upper","tail",16)
        a,b = hold(z,m)
        self.assertTrue((a[:,16:,:11,0]==15).all())
        np.testing.assert_array_equal(a[:,:,11:],self.x[:,:,11:])
        np.testing.assert_array_equal(b,self.m)

    def test_gate_and_no_evidence(self):
        for source,w in [("pose",[.5,0,.5]),("box",[.5,.5,0]),("both",[1,0,0]),
                         ("upper",[1-11/34,0,11/34]),("lower",[1-6/34,0,6/34])]:
            z,m,_ = outage(self.x,self.m,source,"tail",16)
            np.testing.assert_allclose(reliability(z,m),[w,w])
        with self.assertRaises(ValueError):
            reliability(self.x*0,self.m*0)

    def test_reject_test_split(self):
        proc = subprocess.run([sys.executable,"-B",str(SRC/"eval.py"),"--mode","full","--split","test"],
                              capture_output=True,text=True)
        self.assertEqual(proc.returncode,2)
        self.assertIn("--split",proc.stderr)


if __name__=="__main__":
    unittest.main()
