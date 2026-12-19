import unittest
import numpy as np
from ost_floor_l11.uncertainty import LegHistory,guide,persistence_at_points
from ost_floor_l9.splitter import leg_metrics


def person(tid=1,missing=False,x=0):
    return dict(track_id=tid,box=[x,0,x+100,100],scores=[.8]*17,
                keypoints=[[x+50,50] for _ in range(17)],mask=[1]*13+[int(not missing)]*4)


class UncertaintyTest(unittest.TestCase):
    def test_track_isolation_expiry_and_no_recursion(self):
        h=LegHistory()
        h.update(person(),0)
        p=person(2,True)
        self.assertFalse(h.update(p,100000000)[0]['mask'][13])
        missing=person(1,True,5)
        new,age=h.update(missing,100000000)
        self.assertEqual(new['keypoints'][13,0],55.)
        self.assertEqual(age[0],.1)
        self.assertFalse(missing['mask'][13])
        self.assertTrue(h.update(missing,200000000)[0]['mask'][13])
        self.assertFalse(h.update(missing,260000000)[0]['mask'][13])

    def test_jump_and_time_reset(self):
        h=LegHistory()
        h.update(person(),1000)
        self.assertFalse(h.update(person(1,True,100),2000)[0]['mask'][13])
        with self.assertRaises(ValueError):
            h.update(person(),2000)

    def test_speed_limit_and_original_retention(self):
        h=LegHistory()
        h.update(person(),0)
        p=person()
        p['keypoints'][13][0]=80
        obs,age=h.update(p,50000000)
        self.assertFalse(age.any())
        self.assertEqual(obs['keypoints'][13,0],80.)
        pred,_=h.update(person(1,True),100000000)
        self.assertAlmostEqual(pred['keypoints'][13,0],84.)

    def test_spatial_weights(self):
        p=person()
        uv=np.array([[50.,50.],[62.,50.],[70.,50.],[51.,50.]])
        legs=leg_metrics(uv,np.tile([50.,50.],(4,1)),p)
        inside=np.array([True,True,True,False])
        a,b,c,d=[guide(legs,p,inside,g) for g in ('L11-A','L11-B','L11-C','L11-D')]
        self.assertTrue(a[1]>0 and c[1]<0 and a[2]<0 and b[2]>0)
        self.assertTrue(b[0]>b[1]>b[2] and d[0]<b[0])
        self.assertTrue(all(v[3]<0 for v in (a,b,c,d)))
        self.assertTrue((guide([],p,inside,'L11-D')<0).all())

    def test_no_odometry_is_neutral(self):
        bg=type('Mock',(),dict(ok=[False]))()
        np.testing.assert_equal(persistence_at_points(bg,0,np.zeros((3,2))),np.full(3,.5))


if __name__=='__main__':
    unittest.main()
