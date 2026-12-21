"""Synthetic paired test independent of model checkpoints."""
import unittest
from report_k_stability import GROUPS,SEEDS,FIELDS,aggregate


class TestK(unittest.TestCase):
    def test_seed_matching(self):
        data=[dict(domain="Combined",arm=a,measure=m,seed=s,
                   **dict.fromkeys(FIELDS,i*10+(1 if a=="K3" else 0)))
              for i,s in enumerate(SEEDS) for a in GROUPS for m in ("false_sit","macro_f1")]
        _,pairs=aggregate(data[::-1])
        sample=[r for r in pairs if r["arm"]=="K3" and r["baseline"]=="F3"]
        self.assertTrue(sample)
        for row in sample:
            self.assertEqual(row["sd"],0)
            self.assertEqual(row["wins"],5 if row["measure"]=="macro_f1" else 0)
        with self.assertRaises(ValueError):
            aggregate(data[:-1])


if __name__=="__main__":
    unittest.main()
