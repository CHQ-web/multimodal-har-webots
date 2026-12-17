"""Synthetic input isolation, matching and integrity checks."""
import unittest
from unittest.mock import patch

import torch

from evaluate_ost_modalities import ARMS, check_arm
from masked_gcn_tcn import ReferenceGCNTCN
from replay_ost_safer import MEASURES, summarize
from safer_modalities import MotionOnly, SkeletonOnly
from train_safer_modalities import retry_table


class ModalityTests(unittest.TestCase):
    def test_temporary_log_lock(self):
        with (patch("train_safer_modalities.table", side_effect=[PermissionError(), None]) as write,
              patch("train_safer_modalities.time.sleep")):
            retry_table("history.csv", [], [])
            self.assertEqual(write.call_count, 2)

    def setUp(self):
        torch.manual_seed(2026)
        self.full = ReferenceGCNTCN().eval()
        self.x = torch.rand(5,32,17,4)
        self.x[...,3] = 1
        self.m = torch.rand(5,32,5)

    def test_pose_independent_of_box_channels(self):
        model = SkeletonOnly()
        model.load_state_dict(self.full.state_dict())
        a = model(self.x, self.m)
        torch.testing.assert_close(a, self.full(self.x, torch.zeros_like(self.m)))
        torch.testing.assert_close(a, model(self.x, torch.rand_like(self.m)))
        self.assertFalse(torch.equal(a, model(torch.zeros_like(self.x), self.m)))

    def test_box_ignores_pose_and_visibility(self):
        model = MotionOnly()
        model.load_state_dict(self.full.state_dict())
        a = model(self.x, self.m)
        torch.testing.assert_close(a, self.full(torch.zeros_like(self.x), self.m))
        other = self.m.clone()
        other[...,4] = 0
        torch.testing.assert_close(a, model(torch.rand_like(self.x), other))
        self.assertFalse(torch.equal(a, model(self.x, torch.zeros_like(self.m))))

    def test_matching_grid(self):
        rows = [dict(model=arm,extra_pct=p,seed=seed,**dict.fromkeys(MEASURES, .5))
                for arm in ARMS for p in range(0,51,10) for seed in range(2026,2031 if p else 2027)]
        self.assertEqual(len(summarize(rows, ARMS)),30)
        box = [r for r in rows if r["model"]=="E3"]
        info = {"validation":{"macro_f1":.5,"accuracy":.5}}
        check_arm("E3",box,info,{})
        box[-1]["macro_f1"] = .6
        with self.assertRaisesRegex(ValueError, "Motion-only"):
            check_arm("E3",box,info,{})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check_arm("E3",box[1:],info,{})


if __name__ == "__main__":
    unittest.main()
