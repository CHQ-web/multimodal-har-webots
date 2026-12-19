import unittest
import numpy as np
from ost_upfall.model import select, windows, evaluate_clip


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.ft=np.column_stack([np.arange(40),np.zeros(40,dtype=int)])
        self.target=np.tile([44,46,100,180],(40,1))
        self.desk=np.tile([186,58,218,149],(40,1))

    def test_background_never_promoted(self):
        idx,_,_=select(self.ft,self.desk,"Camera2",40)
        self.assertTrue((idx==-1).all())

    def test_target_not_longest(self):
        ft=np.vstack((self.ft,self.ft[10:]+[0,1]))
        idx,_,_=select(ft,np.vstack((self.desk,self.target[10:])),"Camera2",40)
        self.assertTrue((idx[:10]==-1).all())
        np.testing.assert_array_equal(idx[10:],np.arange(40,70))

    def test_competition_abstains(self):
        ft=np.vstack((self.ft,self.ft+[0,1]))
        idx,_,amb=select(ft,np.vstack((self.target,self.target+10)),"Camera1",40)
        self.assertTrue(amb.all() and (idx<0).all())

    def test_identity_break_and_gap(self):
        good=np.ones(40,bool)
        blank=np.zeros(40,bool)
        segment=np.zeros(40,int)
        segment[18:]=1
        np.testing.assert_array_equal(windows(segment,good,blank,blank,8),[2,2])
        segment[:]=0
        good[15:19]=False
        np.testing.assert_array_equal(windows(segment,good,blank,blank,8),[6,6])
        good[15]=True
        np.testing.assert_array_equal(windows(segment,good,blank,blank,8),[0,0])

    def test_joint_sanity_and_mask(self):
        xy=np.full((40,17,2),70.)
        xy[:,0]=-1
        xy[:,1]=150
        s=np.ones((40,17))
        s[:,2]=.2
        stats,a=evaluate_clip(dict(ft=self.ft,box=self.target,xy=xy,scores=s),"Camera1",40,8)
        self.assertEqual(stats["valid_joints"],14*40)
        self.assertFalse(a["mask"][:,:3].any())
        self.assertFalse(a["xy"][:,:3].any())
        self.assertEqual(stats["accepted"],2)

    def test_empty_sequence(self):
        stats,a=evaluate_clip(dict(ft=self.ft[:0],box=self.target[:0],xy=np.empty((0,17,2)),
                                   scores=np.empty((0,17))),"Camera2",40,16)
        self.assertEqual(stats["accepted"],0)
        self.assertTrue((a["track_id"]==-1).all())


if __name__=="__main__":
    unittest.main()
