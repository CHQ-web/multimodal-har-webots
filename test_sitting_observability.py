import unittest
from unittest.mock import patch
import sys
import numpy as np
from report_sitting_observability import selected, counts
from ost_semantic2d import model
from ost_floor_l9 import splitter
with patch.dict(sys.modules,geometry=model,splitter=splitter):
    from ost_observability.eval import masks,nearest


class BeamTests(unittest.TestCase):
    def test_unknown_and_rejected(self):
        self.assertEqual(selected(-1,None,False),'reject')
        self.assertEqual(selected(0,None,False),'unknown')
        self.assertEqual(counts(np.array([True]),None,False),(-1,-1))
        self.assertEqual(counts(np.ones(4,bool),np.array([4,1,6,7]),True),(1,3))

    def test_clock(self):
        self.assertEqual(nearest(np.array([10,20]),15),0)
        self.assertEqual(nearest(np.array([10,20]),22),1)
        self.assertEqual(nearest(np.array([10,20]),8),0)

    def test_exclusion_and_missing_ankle(self):
        p = dict(box=[0,0,100,120],mask=[0]*17,keypoints=[[0,0]]*17,scores=[1.]*17)
        p['keypoints'][13:16] = [[50,60],[0,0],[50,110]]
        p['mask'][13]=p['mask'][15]=1
        uv = np.array([[50,90],[52,90],[68,90]])
        foot = np.tile([[50,110]],(3,1))
        result,n = masks(uv,foot,p,[dict(box=[49,80,51,91])])
        self.assertEqual(n,1)
        self.assertEqual(result['leg'].tolist(),[True,True,False])
        self.assertEqual(result['exclusive'].tolist(),[False,True,False])
        self.assertTrue(result['relaxed'].all())
        p['mask'][15]=0
        result,n = masks(uv,foot,p,[])
        self.assertFalse(result['leg'].any())
        self.assertTrue(result['box'].all())
        self.assertEqual(n,0)


if __name__=='__main__':
    unittest.main()
