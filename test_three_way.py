import unittest
import numpy as np
from semantic_three_way import posture,decide,cross_fit
from semantic_three_report import measure


class ThreeWayChecks(unittest.TestCase):
    def test_missing_geometry_and_repeat(self):
        x=np.zeros((6,17,4))
        for j,k in enumerate((5,11,13,15)):
            x[:,k]=[.1,.2*j,.8,1]
        z,q=posture(x,np.ones(6,bool),np.arange(6))
        dup,qd=posture(x.repeat(2,axis=0),np.ones(12,bool),np.arange(6).repeat(2))
        np.testing.assert_allclose(z,dup)
        self.assertEqual(q,qd)
        self.assertEqual(posture(x,np.zeros(6,bool),np.arange(6))[1],0)
        self.assertEqual(posture(x,np.ones(6,bool),np.zeros(6))[1],0)

    def test_fallback(self):
        base=np.array([[-1,0,1,2]])
        z=np.zeros(4)
        for result in decide(base,z,z,z,np.ones(4)):
            np.testing.assert_array_equal(result,base)
        g,h,m=decide(base,z+2,z,z,np.ones(4))
        self.assertEqual(g[0,3],1)
        self.assertEqual(m[0,0],-1)
        np.testing.assert_array_equal(g,h)

    def test_track_exclusion_and_eval_isolation(self):
        track=np.repeat(np.arange(7),3)
        y=np.tile([0,1,2],7)
        train=track<6
        x=np.random.default_rng(5).normal(size=(len(y),3))
        bank={k:(x,np.ones(len(y),bool)) for k in ("pose","visual","L8")}
        a,p=cross_fit(bank,y,track,train)
        y[~train]=0
        b,q=cross_fit(bank,y,track,train)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(p,q)
        y[track==0]=0
        _,s=cross_fit(bank,y,track,train)
        np.testing.assert_array_equal(s[:,track==0],p[:,track==0])

    def test_directions(self):
        y=np.array([1,1,1,1,0,2,2])
        p=np.array([2,0,1,-1,1,0,1])
        m,_=measure(y,p,p)
        self.assertEqual(m["stand_sit"],.25)
        self.assertEqual(m["sit_stand"],.5)
        self.assertEqual(m["swaps"],2)
        self.assertEqual(m["stand_recall"],.25)


if __name__=="__main__":
    unittest.main()
