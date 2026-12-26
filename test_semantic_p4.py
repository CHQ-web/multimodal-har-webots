import unittest
import numpy as np
from semantic_fusion_heads import radar_features,fuse
from evaluate_semantic_m import metrics


class SemanticChecks(unittest.TestCase):
    def test_dedup(self):
        st=np.arange(6)*100000000
        xy=np.stack([np.arange(6),np.zeros(6)],1)
        for weighted in (False,True):
            def calc(z,p):
                return radar_features(z,p,np.ones(len(z),bool),np.ones(len(z)),np.zeros(len(z)),weighted)
            a=calc(st,xy)
            b=calc(st.repeat(2),xy.repeat(2,0))
            np.testing.assert_array_equal(a[0],b[0])
            self.assertEqual(a[1:],b[1:])
            self.assertEqual(calc(st[:2],xy[:2])[1],0)

    def test_fallback(self):
        p=np.array([[-1,0,1,2]])
        s={k:np.zeros(4) for k in ("L8","L8w","L11w","visual")}
        s["visual"]+=2
        result=fuse(p,s)
        for j in (0,2,3,4):
            np.testing.assert_array_equal(result[j],p)
        np.testing.assert_array_equal(result[1],result[5])
        s["L11w"]-=4
        result=fuse(p,s)
        self.assertTrue((result[:,:,0]==-1).all() and (result[:,:,-1]==2).all())

    def test_direction(self):
        y=np.array([0,0,1,1,1,1])
        pred=np.array([0,1,0,1,2,-1])
        r,_=metrics(y,pred,pred)
        self.assertEqual(r["stand_recall"],.25)
        self.assertEqual(r["stand_walk"],.25)
        self.assertEqual(r["walk_stand"],.5)
        self.assertEqual(r["swaps"],2)


if __name__=="__main__":
    unittest.main()
