"""No private footage required."""
import unittest
import numpy as np
from cross_rise_eval import four,resample,metrics,event,control
from cross_rise_report import reduce_events,reduce_walk
from cross_rise_labels import labels


class Transfer(unittest.TestCase):
    def test_unobserved_and_final_tick(self):
        for a in ([-1]*8,[0,0,1,1,1],[1,1,1,-1,0]):
            p=np.array(a)
            r=metrics(p,p,1)
            self.assertEqual((r["paired"],r["eligible"],r["stable300"]),(0,0,0))

    def test_paired(self):
        p=np.array([1,1,1,0,0,0,1,0])
        r=metrics(p,p,1)
        self.assertEqual((r["fixed_n"],r["fixed_walk"],r["sustained"],r["first_walk_tick"]),(5,4,1,3))
        q=metrics(np.ones_like(p),p,1)
        self.assertEqual((q["rescued"],q["fixed_relapse"],q["ms"]),(1,0,80))

    def test_sitting_reversal(self):
        p=np.array([1,1,1,2,1])
        r=metrics(p,p,1)
        self.assertEqual((r["any_back"],r["relapse"],r["stable300"]),(1,0,0))

    def test_gated_vote(self):
        p=np.array([1,1,1,0,0,0])
        r=four(p,[True]*6,[2]*6,[False]*6)
        np.testing.assert_array_equal(r[3],p)
        np.testing.assert_array_equal(r[1],[1,1,1,1,1,0])
        np.testing.assert_array_equal(r[2],r[1])
        for i in range(1,7):
            np.testing.assert_array_equal(four(p[:i],[True]*i,[2]*i,[False]*i),r[:,:i])

    def test_causal_clock(self):
        for fps in (15,30):
            n=fps*5
            d=dict(index=np.arange(n),tid=np.ones(n),x=np.zeros((n,17,4)),box=np.ones((n,4)))
            r,idx=resample(d,n,fps)
            self.assertEqual(len(idx),125)
            self.assertTrue(np.all(idx*25<=np.arange(125)*fps))
            self.assertTrue(np.all((idx+1)*25>np.arange(125)*fps))
            self.assertTrue(np.all(r["tid"]==1))

    def test_short_follow_up_and_subject_counts(self):
        data=[]
        p=np.ones((4,25),int)
        for i in range(5):
            for h in (20,32):
                event(data,p,4,1,h,source="msr",person=1,role="external",clip=0,
                      action="Sitting->Standing",case="clean",shift=0,seed=i)
        self.assertEqual(len(data),20)
        r=reduce_events(data)[0]
        self.assertEqual((r["events"],r["people"],r["confirmed"],r["early3"]),(1,1,5,5))

    def test_real_walk(self):
        data=[]
        control(data,np.array([[0,0,-1],[0,1,-1],[0,1,-1],[0,0,-1]]),
                np.zeros(3),source="msr",person=1,role="walk")
        r=reduce_walk(data)[1]
        self.assertEqual((r["lost"],r["n"],r["covered"]),(1,3,2))

    def test_direct_is_separate(self):
        self.assertIsNone(labels("msr",3,"a15_s04_e02_rgb")[1])


if __name__=="__main__":
    unittest.main()
