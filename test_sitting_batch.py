"""Analytical checks for the discovery filters, independent of real sample counts."""
import sys,unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
with patch.object(sys,'path',[str(HERE/'ost_semantic_windows'),str(HERE/'ost_floor_l9'),*sys.path]):
    from ost_batch_sitting.screen import measurements,match,windows

def example():
    xy=np.array([[100,50],[98,49],[101,49],[94,51],[105,51],[90,70],[110,70],
                 [91,92],[111,92],[103,105],[123,105],[90,120],[110,120],
                 [130,122],[150,122],[130,166],[150,166]])
    return np.r_[0,xy.ravel(),np.full(17,.9)]
B=np.asarray([[0,500,2.,130,140,130,166],[0,501,2.02,131,140,131,166]])

class TestScreen(unittest.TestCase):
    def test_positive_and_time(self):
        p=measurements(example())
        match([p],B)
        self.assertEqual(p['strict'],1)
        seq=[dict(p,ns=round(i*1e9/15),frame=i,scan=i,track=1,code='unit') for i in range(21)]
        self.assertEqual(len(windows(seq)),1)
        for r in seq: r['scan']=1
        self.assertFalse(windows(seq))

    def test_no_shared_or_single_beam(self):
        a,b=measurements(example()),measurements(example())
        match([a,b],B)
        self.assertEqual((a['hits'],b['hits']),(0,0))
        for n in [0,1]:
            p=measurements(example())
            match([p],B[:n])
            self.assertFalse(p['strict'])

    def test_geometry(self):
        for col in [3,5]:
            p=measurements(example())
            bad=B.copy()
            bad[:,col]-=38
            match([p],bad)
            self.assertFalse(p['strict'])
        a=example()
        a[1+13*2:1+17*2]=[90,148,110,148,90,176,110,176]
        self.assertFalse(measurements(a)['sitting'])
        a=example()
        a[-1]=0
        self.assertFalse(measurements(a)['clear'])

if __name__=='__main__': unittest.main()
