import unittest
import numpy as np
from p_continuity import route,windows,select,ARMS


def stream(n=80):
    x=np.ones((n,17,4),dtype=np.float32)
    return dict(tick=np.arange(n),count=np.ones(n,int),tid=np.zeros(n,int),
                box=np.tile(np.float32([40,40,90,200]),(n,1)),x=x)


class TestContinuity(unittest.TestCase):
    def test_mask_and_causality(self):
        d=stream()
        d["count"][35:38]=0
        d["box"][38:]+=2
        for arm in ARMS:
            r=route(d,{},arm)
            e,x,m=windows(r)
            self.assertFalse(set(range(35,38))&set(e))
            if arm in ("P3","P4"):
                k=list(e).index(38)
                self.assertFalse(x[k,-4:-1].any())
                self.assertFalse(m[k,-4:-1].any())
                self.assertFalse(m[k,-1,:2].any())
            else:
                self.assertEqual(e[e>=38][0],69)
            cut=route({k:v[:37] for k,v in d.items()},{},arm)
            self.assertTrue(np.array_equal(windows(cut)[0],e[e<37]))

    def test_competition(self):
        d=stream()
        d["count"][35]=2
        a=(0,d["box"][35],d["x"][35])
        b=(1,d["box"][35]+500,d["x"][35])
        self.assertIsNone(select([b,a],None,1))
        self.assertEqual(select([b,a],a,1)[0],0)
        for arm in ARMS:
            e=windows(route(d,{35:[b,a]},arm))[0]
            self.assertEqual(35 in e,arm in ("P2","P4"))

    def test_reject_unsafe(self):
        d=stream()
        d["count"][33:40]=0
        d["tid"][40:]=1
        d["box"][40:]+=700
        r=route(d,{},"P4")
        self.assertFalse(r["links"])
        self.assertEqual(windows(r)[0][2],71)
        d["count"][:]=1
        self.assertFalse(route(d,{},"P4")["links"])


if __name__=="__main__":
    unittest.main()
