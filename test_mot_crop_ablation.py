"""Small CPU fixtures for the paired MOT recovery experiment."""
import unittest
import numpy as np
from mot_crop_ablation import audit, recover, stats


def example(tid, valid):
    box = [20., 20., 80., 120.]
    points = [[30.+(i%2)*40, 30.+i*5] for i in range(17)]
    return dict(track_id=tid, box=box, keypoints=points, scores=[.9 if valid else 0.]*17,
                valid_joints=17 if valid else 0, mask=[int(valid)]*17, source="full" if valid else "missing")


class PairedRecovery(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((200,160,3),np.uint8)
        person=example(2,True)
        self.crop=dict(id=2,shape=[124,75,3],reason="recovered",scores=[person["scores"]],
                       keypoints=[(np.array(person["keypoints"])-[12,8]).tolist()])

    def test_crop_and_reprojection(self):
        tracks=[example(2,False)]
        groups=recover(tracks,[self.crop],self.frame)
        self.assertEqual(groups["A"][0]["valid_joints"],0)
        for g in "BC":
            self.assertEqual(groups[g][0]["keypoints"],example(2,True)["keypoints"])
            self.assertEqual(groups[g][0]["valid_joints"],17)

    def test_duplicate_suppressed_only_in_C(self):
        tracks=[example(1,True),example(2,False)]
        groups=recover(tracks,[self.crop],self.frame)
        for g in "ABC":
            self.assertEqual(groups[g][0],tracks[0])
        self.assertEqual(groups["B"][1]["valid_joints"],17)
        self.assertEqual(groups["C"][1],tracks[1])
        rows=list(audit(2,groups,[(7,tracks[0]["box"],.9)],[self.crop]))
        self.assertEqual(sum(r["gt_id"]==7 for r in rows),1)
        self.assertEqual([s["recovered"] for s in stats("test",rows,"all")],[0,1,0])

    def test_small_box_kept_missing(self):
        tracks=[dict(example(3,False),box=[10.,20.,19.,45.])]
        result=recover(tracks,[dict(id=3,reason="small_roi")],self.frame)
        self.assertTrue(all(v==tracks for v in result.values()))

    def test_mismatched_identity_refused(self):
        with self.assertRaises(ValueError):
            recover([example(5,False)],[self.crop],self.frame)

    def test_empty_frame(self):
        self.assertEqual(list(audit(0,recover([],[],self.frame),[],[])),[])


if __name__=="__main__":
    unittest.main()
