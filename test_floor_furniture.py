import unittest
import numpy as np
from ost_floor_furniture.model import Background,decide


class FurnitureTest(unittest.TestCase):
    def setUp(self):
        self.pose=dict(mask=[1]*17,box=[0,0,80,180],scores=[.9]*17)
        self.row=dict(side="left",shank_px=1,floor_ankle_px=2,margin=.3,L5_score=.8)

    def test_compensate_motion_and_ignore_late(self):
        # The robot moves toward a wall at x=5. A delayed scan must not vote.
        st=np.arange(7,dtype=np.int64)*500000000
        xyz=np.zeros((7,9))
        xyz[:,0]=np.arange(7)*.1
        xyz[:,6]=1
        arrival=st.copy()
        arrival[3]=st[-1]+1
        raw=(5-xyz[:,0])[:,None]
        bg=Background(raw,np.ones_like(raw,bool),st,arrival,np.array([[1.,0.]]),
                      np.eye(4),st,xyz)
        self.assertEqual(bg.votes(6,bg.xy(6,slice(None))),(2,2))
        self.assertEqual(bg.votes(0,bg.xy(0,slice(None))),(0,0))
        self.assertEqual(bg.votes(6,np.array([[3.,0.]])),(0,2))

    def test_independent_branches(self):
        d=decide(self.row,self.pose,.135,3,3)
        self.assertEqual((d['L6'],d['L7']),('persistent','accept'))
        wide=decide(self.row,self.pose,.4,0,3)
        self.assertEqual((wide['L6'],wide['L7']),('accept','width'))
        normal=decide(self.row,self.pose,.135,0,3)
        self.assertGreater(normal['weight'],0)
        self.assertGreater(normal['reliability'],d['reliability'])

    def test_missing_leg_keeps_radar_off(self):
        out=decide(dict(self.row,side=''),self.pose,.12,0,0)
        self.assertEqual((out['L7'],out['L8'],out['weight']),('missing_pair','missing_pair',0))

    def test_projection_and_identity(self):
        bad=dict(self.row,floor_ankle_px=100)
        a=decide(bad,self.pose,.15,1,3)
        self.assertEqual(a['L7'],'projection')
        self.assertEqual(a,decide(dict(bad,category='Person',track_id=41),self.pose,.15,1,3))


if __name__=='__main__':
    unittest.main()
