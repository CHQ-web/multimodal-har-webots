"""Synthetic checks for the feature ablation and its paired scoring."""
import unittest
import numpy as np
import torch
from train_f_debias import inputs, reflect, features
from report_f_debias import metrics, paired, summary, PARTS, LEVELS


class TestFDebias(unittest.TestCase):
    def setUp(self):
        self.x=torch.arange(3*32*17*4,dtype=torch.float32).reshape(3,32,17,4)
        self.m=torch.arange(3*32*5,dtype=torch.float32).reshape(3,32,5)

    def test_removal(self):
        for arm in ("F0","F2"):
            self.assertTrue(torch.equal(features(self.m,arm),self.m))
        for arm in ("F1","F3"):
            z=features(self.m,arm)
            self.assertTrue(torch.equal(z[:,:,[0,1,4]],self.m[:,:,[0,1,4]]))
            self.assertFalse(z[:,:,2:4].any())
        self.assertTrue(self.m[:,:,2:4].any())

    def test_flip(self):
        a,b=reflect(self.x,self.m)
        self.assertTrue(torch.equal(a[:,:,13,0],-self.x[:,:,14,0]))
        self.assertTrue(torch.equal(a[:,:,5,1:],self.x[:,:,6,1:]))
        self.assertTrue(torch.equal(b[...,0],-self.m[...,0]))
        self.assertTrue(torch.equal(b[...,1:],self.m[...,1:]))
        x,m=reflect(a,b)
        self.assertTrue(torch.equal(x,self.x) and torch.equal(m,self.m))

    def test_one_mask_before_reflection(self):
        drop=torch.zeros(self.x.shape[:-1],dtype=torch.bool)
        drop[:,16:,15]=True
        clean=self.x.clone()
        z,b=inputs(self.x,self.m,drop,torch.tensor([True,False,True]))
        self.assertFalse(z[0,16:,16].any())
        self.assertFalse(z[1,16:,15].any())
        self.assertTrue(torch.equal(z[1,:16],clean[1,:16]))
        self.assertTrue(torch.equal(b[1],self.m[1]))
        self.assertTrue(torch.equal(clean,self.x))
        self.assertEqual(int((z==0).all(-1).sum()),int(drop.sum()))

    def test_single_class(self):
        s=metrics(np.full(4,2),np.array([0,1,2,2]))
        self.assertEqual((s["sit_recall"],s["sit_walk"],s["sit_stand"]),(.5,1,1))
        self.assertEqual((s["false_sit"],s["macro_f1"]),("",""))
        s=metrics(np.arange(3),np.array([0,2,2]))
        self.assertAlmostEqual(s["macro_f1"],5/9)
        self.assertEqual(s["false_sit"],1.)

    def test_denominators(self):
        values={"clean":{"r":1.}}
        for pct in LEVELS:
            for seed in range(2026,2031):
                values[f"random_{pct}_{seed}"]={"r":pct/100}
        for part in PARTS:
            for pos in ("middle","tail"):
                for n in (4,8,16):
                    values[f"{part}_{pos}_{n}"]={"r":float(part=="upper")}
        s=summary(values,"r")
        self.assertAlmostEqual(s["random_mean"],.3)
        self.assertAlmostEqual(s["skeleton18"],1/3)
        self.assertAlmostEqual(s["random_drop_pp"],70.)

    def test_bootstrap_unit(self):
        s=paired(np.array([1,2,1]),np.array([2,1,2]),np.array([0,0,1]))
        self.assertEqual((s["gained"],s["lost"],s["better"],s["tied"],s["worse"]),(2,1,1,1,0))


if __name__=="__main__":
    unittest.main()
