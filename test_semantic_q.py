import unittest
import numpy as np
from semantic_q_features import legs,history,summarize,pair_features
from semantic_q_radar import metrics
from semantic_q_warning import samples,metrics as early


class QChecks(unittest.TestCase):
    def test_distinct_legs_and_ambiguity(self):
        k = np.zeros((17,2))
        k[13:] = [[20,60],[60,60],[20,90],[60,90]]
        person = dict(box=[0,0,80,95],keypoints=k,mask=[1]*17,track_id=1)
        c = np.zeros((2,10))
        c[:,6:] = [[20,70,20,90],[60,70,60,90]]
        self.assertEqual(legs([person],c,np.array([.1,.1]),0)[1],{13:0,14:1})
        self.assertEqual(legs([person],c[:1],np.array([.1]),0)[1],{13:0})
        self.assertFalse(legs([person,dict(person,track_id=2)],c,np.array([.1,.1]),0)[1])

    def test_history_clock_and_order(self):
        a = np.array([[0.,0.],[.16,0.]])
        b = np.array([[.08,.16],[.32,.08]])
        x,_ = history([0,500000000],[a,b],500000000)
        y,_ = history([0,500000000],[b,a],500000000)
        np.testing.assert_array_equal(x>0,y>0)
        self.assertFalse(np.array_equal(x,y))
        self.assertEqual((history([0,500000000],[a,a],500000000)[0]==255).sum(),2)
        with self.assertRaises(ValueError):
            history([2],[a],1)

    def test_sparse_and_swap(self):
        self.assertEqual(summarize([],[],[],1)[0],{})
        tt = np.arange(8)*100000000
        xy = np.stack([np.array([[0.,0.],[0.,.25]])+[i*.05,0.] for i in range(8)])
        orig = pair_features(tt,xy)
        xy[::2] = xy[::2,::-1]
        np.testing.assert_allclose(orig,pair_features(tt,xy))
        self.assertIsNone(pair_features(tt[:5],xy[:5]))

    def test_coverage(self):
        r = metrics(np.array([0,0,1]),np.array([np.nan,-1.,1.]),np.ones(3,bool))
        self.assertEqual(r["covered"],2)
        self.assertEqual(r["ba"],1.)
        self.assertAlmostEqual(r["correct_all"],2/3)

    def test_no_future_inputs_or_bridged_gaps(self):
        seq = [dict(frame=i,stamp=i*66_000_000,arrival=i*66_000_000,valid=15,log_height=4,
                    cx=0.,cy=0.,height=55,conf=.9,track=1,scene="test") for i in range(7)]
        before = list(samples([seq],"skeleton",3))[0]
        seq[3].update(valid=0,conf=0.,height=2,cx=80)
        after = list(samples([seq],"skeleton",3))
        self.assertEqual(after[0]["lead_ms"],198)
        for k in before.keys()-{"fail","onset","lead_ms","arrival_lead_ms"}:
            self.assertEqual(before[k],after[0][k])
        m = early(after,np.ones(len(after)),.5)
        self.assertEqual((m["events"],m["warned"],m["ahead180"]),(1,1,1))
        seq[2]["arrival"] = 1
        reset = list(samples([seq],"skeleton",3))
        self.assertEqual([r["frame"] for r in reset],[2])
        self.assertEqual(reset[0]["recent_min"],seq[2]["valid"])


if __name__=="__main__":
    unittest.main()
