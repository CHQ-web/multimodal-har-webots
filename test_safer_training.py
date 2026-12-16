"""Small synthetic checks for development data QA and paired training."""
import unittest

import numpy as np
import torch

from safer_quality import check_features, schedule
from train_safer_gcn_tcn import MODELS, augmented_batches, criterion_for, loaders, subject_scores


class SaferTrainingTests(unittest.TestCase):
    def test_paired_dropout(self):
        x = torch.ones(128, 32, 17, 4)
        x[:, :, 0] = 0
        m = torch.ones(128, 32, 5)
        y = torch.arange(128) % 3
        def sample(epoch):
            return next(augmented_batches([(x,m,y)], .4, 2026, epoch))
        z, motion, labels = sample(1)
        self.assertTrue(torch.equal(z, sample(1)[0]))
        self.assertFalse(torch.equal(z, sample(2)[0]))
        self.assertTrue(torch.equal(z, z[..., 3:].expand_as(z)))
        self.assertTrue((z <= x).all())
        self.assertTrue((x[:, :, 1:] == 1).all())
        self.assertIs(motion, m)
        self.assertIs(labels, y)
        self.assertAlmostEqual(float(1-z.sum()/x.sum()), .2, delta=.05)

    def setUp(self):
        self.x = np.ones((3, 32, 17, 4), np.float32)
        self.x[..., :2] = 0
        self.m = np.ones((3, 32, 5), np.float32)
        self.m[..., :2] = 0

    def test_schedule(self):
        self.assertEqual(schedule([[1, 1640, 2]], 8), {32: 2, 40: 2})
        self.assertFalse(schedule([[1, 1281, 0]], 8))
        with self.assertRaises(ValueError):
            schedule([[0, 1600, 0], [0, 1600, 1]], 8)

    def test_mask_and_gaps(self):
        self.x[:, 1:4] = 0
        self.m[:, 1:4, 4] = 0
        self.assertTrue((check_features(self.x, self.m) == 29).all())
        self.m[0, 4, 4] = 0
        with self.assertRaises(ValueError):
            check_features(self.x, self.m)
        self.x[0, 4] = 0
        with self.assertRaises(ValueError):
            check_features(self.x, self.m)

    def test_invalid_scores(self):
        self.x[0, 0, 1, 2] = .2
        with self.assertRaises(ValueError):
            check_features(self.x, self.m)
        self.x[0, 0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            check_features(self.x, self.m)

    def test_equal_order(self):
        data = dict(X=self.x, motion=self.m, y=np.arange(3))
        order = []
        for model in MODELS.values():
            model()
            sets = loaders(dict(train=data, validation=data), 2, 2026)
            order.append([torch.cat([batch[2] for batch in sets["train"]]).tolist() for _ in range(4)])
            self.assertEqual(torch.cat([b[2] for b in sets["validation"]]).tolist(), [0,1,2])
        self.assertEqual(*order)

    def test_subject_without_sitting(self):
        y = np.array([0,1,2,2])
        scores = subject_scores(y,y,np.array(["a","a","b","b"]))
        self.assertEqual(scores[0]["Sitting_f1"], "")
        self.assertEqual(scores[0]["macro_f1_present_classes"], 1.)
        _, w = criterion_for(y, torch.device("cpu"))
        self.assertTrue(torch.allclose(w, torch.tensor([4/3,4/3,2/3])))


if __name__ == "__main__":
    unittest.main()
