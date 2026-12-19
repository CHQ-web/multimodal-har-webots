import unittest
import numpy as np
from ost_floor_l10.temporal import History,accumulate,select


class Synthetic:
    def __init__(self):
        self.st=np.arange(12)*25_000_000
        self.sa=self.st+20_000_000
        self.offset=np.column_stack([np.arange(12)*.08,np.zeros(12)])
        self.ok=np.ones(12,bool)
        self.valid=np.ones((12,2),bool)
        self.rot=np.tile(np.eye(2),(12,1,1))

    def xy(self,j,indices):
        return np.array([[3.,0.],[3.,.01]])[indices]-self.offset[j]


class TemporalTest(unittest.TestCase):
    def test_pose_compensation_and_unique_history(self):
        hist=History(Synthetic())
        q=np.array([0])
        plain=hist.collect(10,q,False)
        aligned=hist.collect(10,q,True)
        self.assertEqual(np.sum(plain[1]>=0),1)
        for n in (3,5,10):
            count,score,xy=accumulate(*aligned,n)
            self.assertEqual(count[0],n)
            self.assertAlmostEqual(score[0],1.)
            np.testing.assert_allclose(xy,[[2.2,0.]])

    def test_missing_odom_and_delayed_scan(self):
        bg=Synthetic()
        bg.ok[8]=False
        bg.sa[9]=bg.sa[10]+1
        _,ids,_=History(bg).collect(10,np.array([0]),True)
        self.assertEqual(ids[0,:4].tolist(),[0,-1,-1,0])

    def test_first_scan_has_no_history(self):
        pack=History(Synthetic()).collect(0,np.array([0]),True)
        self.assertEqual(accumulate(*pack,10)[0][0],1)

    def test_no_future_or_excess_history(self):
        bg=Synthetic()
        hist=History(bg)
        a=accumulate(*hist.collect(10,np.array([0]),True),3)
        bg.offset[[0,1,2,3,4,5,6,7,11]]+=100
        b=accumulate(*History(bg).collect(10,np.array([0]),True),3)
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)

    def test_guidance_and_reliability(self):
        pack=History(Synthetic()).collect(10,np.array([0]),True)
        self.assertEqual(accumulate(*pack,10,np.zeros((1,10)))[0][0],0)
        pos=np.array([[0.,0.],[.2,0.]])
        ok=np.ones(2,bool)
        counts=np.array([7,6])
        s=np.array([.75,.73])
        self.assertEqual(select(pos,ok,ok,counts,10,s)[0],'ambiguous')
        self.assertEqual(select(pos,ok,ok,counts-2,10,s)[0],'sparse')
        self.assertEqual(select(pos,~ok,ok,counts,10,s)[0],'pose_or_time')
        self.assertEqual(select(pos,ok,ok,counts,10,s*.5)[0],'low_score')
        self.assertEqual(select(pos,ok,ok,counts,10,np.array([.77,.6])),('accept',0))


if __name__=='__main__':
    unittest.main()
