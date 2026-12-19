import unittest
import numpy as np
from ost_floor_l9.splitter import partition, choose, leg_metrics, refine


class SplitterTest(unittest.TestCase):
    def test_depth_and_distance_scaling(self):
        self.assertEqual(partition([2]*4+[2.07]*4,.004),[(0,4),(4,8)])
        self.assertEqual(partition([10]*4+[10.07]*4,.004),[(0,8)])

    def test_notch_and_flat(self):
        self.assertEqual(partition([2]*3+[2.04]+[2]*3,.004),[(0,3),(3,7)])
        self.assertEqual(partition([2]*50,.004),[(0,50)])
        with self.assertRaises(ValueError):
            partition([2,np.nan,3],.004)

    def test_gate(self):
        a=dict(state='viable',beam=5,score=.54)
        b=dict(state='viable',beam=7,score=.56)
        self.assertEqual(choose([a]),('low_score',None))
        self.assertEqual(choose([a,b]),('ambiguous',None))
        a['state']='width'
        self.assertEqual(choose([a,b]),('accept',b))

    def test_masks(self):
        p=dict(keypoints=np.zeros((17,2)),mask=[0]*17,scores=[1.]*17,box=[0,0,10,40])
        uv=np.array([[0.,0.]])
        self.assertEqual(leg_metrics(uv,uv,p),[])
        p['mask'][13]=p['mask'][15]=1
        self.assertEqual(leg_metrics(uv,uv,p)[0][3][0],1.)

    def test_reselection_has_no_class_or_id_dependency(self):
        class Fake:
            raw=np.array([[2.]*4+[2.1]*4])
            st=np.array([0])
            def xy(self,j,s):
                return np.column_stack([np.arange(8)*.02,self.raw[j]])[s]
            def votes(self,j,pts):
                return 0,3
        class Geometry:
            params=()
        def proj(xyz):
            return np.column_stack([xyz[:,0]*1000,xyz[:,1]*10])
        def gate(*args):
            return dict(reliability=.8)
        r=dict(scan=0,start_beam=0,end_beam=7,beam=3,rgb_ns=20000000,L5_score=.7,margin=.2)
        p=dict(keypoints=np.tile([100.,21.],(17,1)),mask=[1]*17,scores=[1.]*17,box=[0,0,150,50])
        def predict(q):
            return refine(q,p,Fake(),Geometry(),0,.004,.00001,gate,proj,.35)
        act,best,runs=predict(r)
        self.assertEqual(act,'accept')
        self.assertEqual(best['beam'],5)
        self.assertEqual((act,best,runs),predict(dict(r,track_id=41,category='Table')))
        self.assertEqual(predict(dict(r,rgb_ns=70000000))[0],'no_child')


if __name__=='__main__':
    unittest.main()
