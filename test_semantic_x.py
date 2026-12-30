"""Synthetic confirmation, adaptive release and stream isolation checks."""
import unittest
import numpy as np
from semantic_x_policy import ARMS,apply,evidence,hold


def simulate(arm,labels,risk=True,budget=2):
    raw=np.fromiter(map(int,labels),int)
    return "".join(map(str,hold(arm,raw,np.full(len(raw),risk),np.full(len(raw),budget))))


class PostConfirm(unittest.TestCase):
    def test_not_before_third(self):
        for arm in ARMS:
            self.assertEqual(simulate(arm,"00110110111"),"00110110111")

    def test_short_burst(self):
        self.assertEqual(simulate("X0","1110000"),"1110000")
        self.assertEqual(simulate("X1","1110000"),"1111000")
        self.assertEqual(simulate("X2","1110000"),"1111100")
        self.assertEqual(simulate("X5","1110000"),"1111100")

    def test_no_feedback(self):
        self.assertEqual(simulate("X3","111"+"001"*4+"00"),"1"*15+"00")
        self.assertEqual(simulate("X3","111200"),"111200")

    def test_no_risk(self):
        for arm in ("X3","X5"):
            self.assertEqual(simulate(arm,"111001",False),"111001")

    def test_fast_release_and_no_relock(self):
        for arm in ("X4","X5"):
            np.testing.assert_array_equal(hold(arm,[1,1,1,0,0],[1]*5,[2,2,2,0,2]),[1,1,1,0,0])
            self.assertEqual(simulate(arm,"11100",True,1),"11110")

    def test_contiguous(self):
        raw=np.array([[1,1,1,0,0]])
        sig=dict(risk=np.ones(5,bool),budget=np.full(5,2))
        y=apply(raw,sig,[slice(0,3),slice(3,5)])
        np.testing.assert_array_equal(y,np.repeat(raw[None],6,axis=0))
        for arm in ARMS:
            np.testing.assert_array_equal(hold(arm,[1,1,1,-1,0],[1]*5,[2]*5),[1,1,1,-1,0])

    def test_timeout(self):
        seq=[1]*17+[0]
        self.assertEqual(hold("X5",seq,[1]+[0]*17,[2]*18)[-1],1)
        seq=[1]*18+[0]
        self.assertEqual(hold("X5",seq,[1]+[0]*18,[2]*19)[-1],0)

    def test_prefix(self):
        raw=np.random.default_rng(120).integers(0,2,60)
        for arm in ARMS:
            ref=hold(arm,raw,[1]*60,[2]*60)
            for n in range(1,61):
                np.testing.assert_array_equal(ref[:n],hold(arm,raw[:n],[1]*n,[2]*n))

    def test_observability(self):
        x=np.zeros((5,32,17,4))
        m=np.zeros((5,32,5))
        m[...,3:]=[.5,1]
        m[1,-4:,0]=7/1280
        m[2,-4:,0]=10/1280
        m[3,-2,4]=0
        x[4,-5:,:,3]=1
        x[4,-1,15,0]=.12
        sig=evidence(x,m,dict(decay=np.ones(5)))
        np.testing.assert_array_equal(sig["budget"],[2,1,0,0,0])


if __name__=="__main__":
    unittest.main()
