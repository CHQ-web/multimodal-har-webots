import unittest
import numpy as np
from report_f_stability import aggregate, compare, stats, SEEDS, ARMS, FIELDS


class TestStability(unittest.TestCase):
    def test_stats(self):
        self.assertAlmostEqual(stats([1,2,3,4,5])["sd"],np.sqrt(2.5))
        with self.assertRaises(ValueError):
            stats([1,2,3,4])
        s=compare([1,2,3,4,5],[2,2,2,3,4])
        self.assertEqual((s["wins"],s["ties"],s["losses"]),(3,1,1))

    def test_direction(self):
        trial=[dict(domain="Combined",arm=a,seed=s,measure=m,
                    **{k:float(i) for k in (*FIELDS,"epoch10","random_mean_drop","skeleton18_drop")})
               for m in ("macro_f1","false_sit") for i,a in enumerate(ARMS) for s in SEEDS]
        _,pairs=aggregate(trial[::-1])
        wins={(r["measure"],r["condition"]):r["wins"] for r in pairs if r["arm"]=="F3"}
        self.assertEqual(wins["macro_f1","clean"],5)
        self.assertEqual(wins["false_sit","clean"],0)
        self.assertEqual(wins["macro_f1","skeleton18_drop"],0)
        with self.assertRaises(ValueError):
            aggregate(trial[:-1])


if __name__=="__main__":
    unittest.main()
