import tempfile
import unittest
from pathlib import Path
import numpy as np

from ost_semantic_windows.model import (grids,transitions,pose_quality,features,overlap,
                                         longest_missing,motion,LIMIT)
from semantic2d_action_review import validate,FIELDS
from real_data import table


class Windows(unittest.TestCase):
    def test_causal(self):
        t=np.arange(0,3_000_000_000,67_000_000)
        batch=list(grids(t))
        self.assertEqual(len(batch),2)
        for clock,idx,age in batch:
            self.assertEqual(len(clock),32)
            self.assertTrue((age>=0).all() and (age<LIMIT).all())
            self.assertTrue((clock-t[idx]==age).all())
            self.assertLess(len(np.unique(idx)),32)
            self.assertEqual(clock[-1]-clock[0],1240000000)
        self.assertEqual(batch[1][0][0]-batch[0][0][-1],40_000_000)
        with self.assertRaises(ValueError):
            list(grids(np.array([1,1,2])))

    def test_gap_and_jump(self):
        t=np.array([0,40,320,1240])*1_000_000
        self.assertGreater(next(grids(t))[2].max(),LIMIT)
        b=np.array([[10.,0,30,60],[10,0,30,60],[110,0,130,60],[110,0,130,60]])
        p=np.zeros((4,17,4));p[:,:,3]=1;p[3,:,1]=1.
        flags=transitions(b,p,np.array([2,3,5,6]),t)
        self.assertTrue(flags["gap"][2] and flags["box_jump"][2] and flags["pose_jump"][3])
        self.assertFalse(flags["box_jump"][1])
        self.assertEqual(overlap(b[0],b[1:]),1.)
        self.assertEqual(overlap(b[0],b[2:]),0.)

    def test_mask_and_motion(self):
        b=np.tile([1.,1.,41.,101.],(32,1))
        valid=np.ones((32,17),bool);valid[3:7]=False
        p=features(b,np.tile([21.,51.],(32,17,1)),np.ones((32,17)),valid)
        self.assertEqual(pose_quality(p),(28,False))
        self.assertFalse(p[3:7].any())
        self.assertFalse(p[:,:,:2].any())
        self.assertEqual(longest_missing(valid[:,0]),4)
        self.assertEqual(longest_missing(np.zeros(32,bool)),32)
        self.assertEqual(motion(b).shape,(32,5))
        self.assertTrue((motion(b)[:,4]==1).all())

    def test_export_validation(self):
        row=dict(zip(FIELDS,["T0","0","1","22","Standing","Same","8","mock"]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"demo.csv"
            table(path,[row],FIELDS)
            self.assertEqual(validate(path,[row],"mock")["T0"]["action"],"Standing")
            for changes in [dict(action="fake"),dict(step="0"),dict(identity="1"),
                            dict(manifest="other"),dict(track_id="5"),dict(window_id="other")]:
                table(path,[dict(row,**changes)],FIELDS)
                with self.assertRaises(ValueError):
                    validate(path,[row],"mock")
            table(path,[row,row],FIELDS)
            with self.assertRaises(ValueError):
                validate(path,[row],"mock")


if __name__=="__main__":
    unittest.main()
