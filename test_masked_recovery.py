"""Regressions for joint/box missingness in the training and inference path."""
import unittest

import numpy as np
import torch

from masked_gcn_tcn import MaskedGCNTCN
from masked_recovery_windows import window


class MaskedRecoveryTests(unittest.TestCase):
    def test_unobserved_joints_do_not_change_logits(self):
        torch.manual_seed(31)
        model = MaskedGCNTCN().eval()
        x = torch.randn(2, 32, 17, 4)
        x[..., 3] = torch.rand(2, 32, 17) > .4
        x[:, 8:11, :, 3] = 0
        altered = x.clone()
        altered[..., :3].masked_fill_(~x[..., 3:].bool(), float('nan'))
        motion = torch.rand(2, 32, 5)
        motion[..., 4] = 1
        motion[:, 8:11, 4] = 0
        with torch.no_grad():
            output = model(x, motion)
            self.assertTrue(torch.isfinite(output).all())
            torch.testing.assert_close(output, model(altered, motion))

    def test_missing_box_and_box_without_pose_have_distinct_masks(self):
        boxes = {f: [f, 0, f+60, 120] for f in range(1, 33) if f != 9}
        poses = {f: np.ones((17,4), dtype=np.float32) for f in boxes}
        poses[10] *= 0
        (x, motion), reason = window(boxes, poses, 32)
        self.assertIsNone(reason)
        self.assertEqual(x[8:10, :, 3].sum(), 0)
        np.testing.assert_array_equal(motion[8:10, 4], [0., 1.])


if __name__ == '__main__':
    unittest.main()
