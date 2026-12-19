import unittest

import numpy as np
import torch

from evaluate_fusion_abcd import DOMAINS, LEVELS, aggregate
from ost_safer.data import masks
from train_fusion_v2 import epoch_dropout
from train_safer_gcn_tcn import augmented_batches


class PairedAblation(unittest.TestCase):
    def test_exact_previous_training_draws(self):
        cfg = dict(batch_size=32, seed=2026, joint_dropout=.4)
        g = torch.Generator().manual_seed(22)
        x = torch.rand(67, 32, 17, 4, generator=g)
        x[x[..., 3]<.3] = 0
        visible = x[..., 3] > .5
        order = torch.randperm(67, generator=g)
        batches = [(x[ids], None, None) for ids in order.split(32)]
        prior = torch.cat([v for v, _, _ in augmented_batches(batches, .4, 2026, 9)])
        first = epoch_dropout(order, visible, cfg, 9)
        second = epoch_dropout(order, visible, cfg, 10)
        self.assertFalse((first & ~visible).any())
        self.assertFalse(torch.equal(first, second))
        self.assertTrue(torch.equal(first, epoch_dropout(order, visible, cfg, 9)))
        self.assertTrue(torch.equal(x.masked_fill(first[...,None], 0)[order], prior))
        self.assertFalse(epoch_dropout(order, visible, dict(cfg, joint_dropout=0.), 9).any())

    def test_nested_visible_joint_masks(self):
        x = np.ones((4,32,17,4), np.float32)
        x[:,::3,3] = 0
        orig = x.copy()
        used = int(x[...,3].sum())
        cases = set()
        last = {}
        for pct, seed, z, missing in masks(x):
            cases.add((pct,seed))
            remain = used-round(used*pct/100)
            self.assertEqual(z[...,3].sum(), remain)
            self.assertAlmostEqual(missing, 100*(1-remain/x[...,3].size))
            self.assertTrue((z <= last.get(seed,x)).all())
            self.assertTrue((z[z[...,3]==0] == 0).all())
            last[seed] = z
        np.testing.assert_equal(x, orig)
        self.assertEqual(len(cases), 26)

    def test_paired_effects_and_fail_closed(self):
        rows = [dict(model=arm, domain=src, extra_pct=p, seed=s, mask_sha256=str((p,s)),
                     macro_f1=f, accuracy=f, total_missing_pct=p, f1_drop_pp=0, subject_acc=f,
                     Walking_f1=f, Standing_f1=f, Sitting_f1=f)
                for src in DOMAINS for p in LEVELS for s in range(2026,2031 if p else 2027)
                for arm, f in zip("ABCD", [.7,.75,.8,.9])]
        summary, effects = aggregate(rows)
        self.assertEqual((len(summary), len(effects)), (72,18))
        self.assertAlmostEqual(effects[3]["C_minus_A_pp"],10.)
        self.assertAlmostEqual(effects[3]["D_minus_B_pp"],15.)
        self.assertAlmostEqual(effects[3]["interaction_pp"],5.)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])
        rows[6]["mask_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            aggregate(rows)


if __name__ == "__main__":
    unittest.main()
