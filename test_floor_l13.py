import sys
import unittest
from unittest.mock import patch
import numpy as np
from ost_semantic2d import model as geom
from ost_floor_l9 import splitter
from ost_floor_furniture import model
from ost_floor_l12 import candidates
from report_semantic2d_floor_l13 import point_metrics
with patch.dict(sys.modules,geometry=geom,splitter=splitter,model=model,candidates=candidates):
    from ost_floor_l13.features import local_features,changes
    from ost_floor_l13.learn import labels_for_training,assign,split_check


class L13Checks(unittest.TestCase):
    def test_invalid_and_boundary(self):
        r = np.array([1.,2.,np.nan,1.])
        d,b = local_features(r,np.isfinite(r),np.array([0,1,3]))
        self.assertEqual(d[0,0],0)
        self.assertEqual(d[1,1],0)
        self.assertTrue(np.isfinite(b).all())

    def test_arc(self):
        x = np.array([2.,1.97,1.96,1.97,2.])
        self.assertGreater(local_features(x,np.ones(5,bool),np.array([2]))[1][0],0)

    def test_no_odometry(self):
        class Missing:
            ok = [False]
        x,past = changes(Missing(),0,[1,2])
        self.assertTrue((x==.04).all())
        self.assertEqual(past,0)

    def test_no_late_scans(self):
        class Late:
            ok = np.ones(4,bool)
            st = np.array([0,100_000_000,200_000_000,300_000_000])
            sa = np.array([0,300_000_000,200_000_000,300_000_000])
            offset = np.zeros((4,2))
            rot = np.repeat(np.eye(2)[None],4,axis=0)
            def xy(self,j,ids):
                return np.zeros((len(ids),2))
        _,seen = changes(Late(),2,[0])
        self.assertEqual(seen,0)

    def test_labels(self):
        src = dict(x=np.arange(3),points=np.array([[0,0],[1,0],[2,0]]),keys=np.array([[0,1,i] for i in range(3)]))
        ref = dict(labels=np.array([[4],[4],[7]]),source_index=np.array([1,-1,2]))
        X,y = labels_for_training(src,ref)
        self.assertEqual(X.tolist(),[0,2])
        self.assertEqual(y.tolist(),[1.,0.])

    def test_split(self):
        d = dict(floor=4,fields=['x'],keys=np.array([[1,1,1,9]]))
        with self.assertRaises(ValueError):
            split_check(d,d)
        with self.assertRaises(ValueError):
            split_check(d,dict(d,floor=8))
        split_check(d,dict(d,floor=8,keys=np.array([[1,1,1,10]])))

    def test_exclusive_and_fallback(self):
        d = dict(keys=np.array([[1,1],[1,2],[2,2]]),points=np.array([[0,10,10,1],[1,11,10,1],[2,10,10,1]]),
                 x=np.array([[.6,.65,.65,.65],[.9,.8,.8,.8],[.95,.9,.9,.9]]))
        ix,_ = assign(d,np.array([.9,.98,.799]))
        self.assertEqual(ix[:,3].tolist(),[-1,1,-1])
        self.assertEqual(ix[:,0].tolist(),[-1,1,2])

    def test_ties_and_empty(self):
        metrics = point_metrics(np.array([False,True]),np.ones(2),.8)
        self.assertEqual(metrics['ap'],.5)
        self.assertIsNone(point_metrics(np.array([False]),np.zeros(1),.8)['ap'])


if __name__=='__main__':
    unittest.main()
