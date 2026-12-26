import unittest
import numpy as np
from semantic_walk import switch, sustained, fit_policy, gate_design, variants
from semantic_three_way import decide
from audit_semantic_walk import floor_margin


class WalkChecks(unittest.TestCase):
    def test_locked_sitting_and_missing(self):
        np.testing.assert_array_equal(switch(np.array([[-1, 0, 1, 2]]),
                                             np.array([1., 1., -1., -1.])), [[-1, 1, 0, 2]])

    def test_continuity(self):
        t = np.arange(12)
        b = np.column_stack([t, t*0, t+2, t*0+10])
        args = (b, t*100000000, t, t >= 0)
        self.assertAlmostEqual(sustained(*args), 1.)
        self.assertAlmostEqual(sustained(*(x.repeat(2, axis=0) for x in args)), 1.)
        self.assertEqual(sustained(b, t*100000000, t, (t < 4) | (t >= 8)), 0.)
        b[6:] = b[6:][::-1]
        self.assertEqual(sustained(*args), 0.)

    def test_minimum_margin(self):
        v = np.array([1., -1., .1])
        r = np.array([-3., 2., -.01])
        brute = np.min([v + g*r - .05 for g in np.linspace(0, 1, 101)], axis=0)
        np.testing.assert_allclose(floor_margin(v, r, .05), brute)

    def test_eval_isolation(self):
        y = np.arange(24) % 2
        train = np.arange(24) < 16
        m = np.stack([y, y])
        v = 2*m - 1.
        speed = 1.1 - y
        x = gate_design(m, v[0], v[0], np.ones(24), speed)
        def train_policy():
            return fit_policy(y, np.arange(24), train, m, v, v[0], x, speed, train)
        prior = train_policy()
        y[~train] = 0
        x[:, ~train] = 50.
        speed[~train] = 0.
        self.assertEqual(prior, train_policy())

    def test_gate_fallback(self):
        y = np.arange(24) % 2
        p = np.stack([y, y])
        radar = .3 * (2*y - 1)
        radar[12:] = 0
        gate = np.ones(24)*.8
        z = np.zeros(24)
        _, m9, m10 = decide(p, z, z, gate*radar, np.ones(4))
        preds, _, _ = variants(p, m9, m10, z, z, radar, gate, np.ones(4), gate, 1.-y,
                               radar != 0, y, np.arange(24), np.arange(24) < 16)
        for arm in ("M13", "M14"):
            np.testing.assert_array_equal(preds[arm][:, 12:], preds[arm+"_zero"][:, 12:])


if __name__ == "__main__":
    unittest.main()
