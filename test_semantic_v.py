"""Deterministic checks for confirmation, early errors and missing poses."""
import unittest
import numpy as np
from semantic_v_policy import ARMS,prepare,policy,confirm_state
from semantic_u_policy import decide
from report_semantic_v import event_metrics


class TestV(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((1,32,17,4),dtype=np.float32)
        self.x[...,3]=1
        self.x[:,:,11:13,1]=-.1
        self.x[:,:,13:15,1]=.1
        self.x[:,:,15:17,1]=.4
        self.m=np.zeros((1,32,5))
        self.m[...,3:]=[.5,1]
        self.heads={k:dict(mu=[0]*n,sd=[1]*n,beta=[2]+[0]*n)
                    for k,n in (("knee",4),("direction",24),("legs",14))}
        self.b=prepare(self.x,self.m,self.heads)

    def run_arm(self,arm,n=2):
        a=np.array([[2]])
        return policy(arm,a,np.array([[n]]),a,self.b,self.heads).item()

    def test_unchanged(self):
        a=np.array([[-1],[1],[0],[2]])
        n=np.array([[-1],[0],[1],[2]])
        for arm in ARMS:
            r=policy(arm,a,n,a,self.b,self.heads)
            np.testing.assert_array_equal(r[:3],a[:3])
            if arm=="V0":
                np.testing.assert_array_equal(r,decide("U2",a,n,a,self.b,self.heads))

    def test_hysteresis(self):
        np.testing.assert_array_equal(confirm_state(np.array([
            [-1,-1,-1,1,1],[0,0,0,0,0],[1,1,1,-.2,-.2],[1,1,1,-1,.1]])),
            [False,False,True,False])

    def test_recovery(self):
        self.x[:,-10:-2]=0
        self.b=prepare(self.x,self.m,self.heads)
        self.assertEqual(self.run_arm("V4"),2)
        self.assertEqual(self.run_arm("V5"),1)
        self.x[:,-2:]=0
        self.b=prepare(self.x,self.m,self.heads)
        for arm in ARMS:
            self.assertEqual(self.run_arm(arm),2)

    def test_prefix(self):
        self.heads["knee"]["beta"]=[0,0,1,0,0]
        ref=prepare(self.x,self.m,self.heads)["votes"]
        self.x[:,-2:,15:17,1]=-.2
        v=prepare(self.x,self.m,self.heads)["votes"]
        np.testing.assert_array_equal(ref[:,:3],v[:,:3])
        self.assertLess(v[0,-1],ref[0,-1])

    def test_direction(self):
        self.b["votes"][:,:2]=-1
        self.assertEqual(self.run_arm("V2",0),0)
        self.assertEqual(self.run_arm("V3",0),1)
        self.b["legs"][:]=-3
        self.assertEqual(self.run_arm("V5",0),0)

    def test_strict(self):
        rows=[dict(ms=ms,any_pre=early,pre="1 2" if early else "2 2",revert=drop,
                   trace="0 1 1 1",walk8=1,sit8=0)
              for ms,early,drop in [(280,1,0),(280,0,1),(320,0,0),(1280,0,0)]]
        m=event_metrics(rows)
        self.assertEqual((m["within_300"],m["clean_hit"],m["stable_hit"]),(2,1,0))


if __name__=="__main__":
    unittest.main()
