import unittest
import numpy as np
from ost_sitting.model import recover,shank_match


class TestSitting(unittest.TestCase):
    def setUp(self):
        self.box=np.array([[20.,5.,100.,155.]])
        self.pose=np.zeros((17,3))
        self.pose[[13,15]]=[[60,100,.8],[60,140,.9]]
        self.c=np.array([[99,101,100,4,4,0,60,120,60,147.]])

    def test_projection_and_lock(self):
        self.assertEqual(shank_match(self.box,[self.pose],self.c,0,[-1]),[0])
        self.assertEqual(shank_match(self.box,[self.pose],self.c,0,[100]),[-1])
        self.assertEqual(shank_match(self.box,[self.pose],self.c,0,[-1])[0],0)
        self.assertEqual(shank_match(self.box,[self.pose],self.c[:0],0,[-1]),[-1])
        self.pose[13,2]=.3
        self.assertEqual(shank_match(self.box,[self.pose],self.c,0,[-1]),[-1])

    def test_competing_boxes(self):
        boxes=np.vstack((self.box,self.box))
        poses=[self.pose,self.pose]
        self.assertEqual(shank_match(boxes,poses,self.c,0,[-1,-1]),[-1,-1])
        self.assertEqual(shank_match(boxes,poses,self.c,0,[100,-1]),[-1,-1])

    def test_recovery(self):
        xy=np.column_stack((np.full(17,60),np.linspace(10,140,17)))
        p=dict(track_id=1,box=self.box[0],keypoints=xy,scores=np.ones(17),mask=[0]*17)
        entry=dict(xy=[xy],scores=[np.full(17,.85)])
        poses,flags=recover([p],{1:entry})
        self.assertEqual(flags,["context"])
        self.assertEqual(sum(poses[0][:,2]>=.3),17)
        q=dict(p,track_id=2,mask=[1]*17)
        self.assertEqual(recover([p,q],{1:entry})[1],["competition","unchanged"])
        self.assertEqual(recover([p],{1:dict(xy=[xy+500],scores=entry["scores"])})[1],["support"])
        self.assertEqual(recover([p],{1:dict(xy=[xy,xy],scores=entry["scores"]*2)})[1],["ambiguous"])


if __name__=="__main__":
    unittest.main()
