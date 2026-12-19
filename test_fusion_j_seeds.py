import unittest

from fusion_seed_stats import metrics, paired, summarize, ARM_NAMES, DOMAINS, OUTAGES

SEEDS = (2026,3026,4026,5026,6026)


def grid():
    rows = [dict(kind="outage",frames=0,macro_f1=.8)]
    for s in OUTAGES:
        for p in ("middle","tail"):
            for n in (4,8,16):
                rows.append(dict(kind="outage",frames=n,position=p,source=s,macro_f1=.7))
    for s in ("pose","box","both"):
        for n in (20,24,28):
            rows.append(dict(kind="extended",frames=n,position="tail",source=s,macro_f1=.1))
    for pct in range(0,51,10):
        for seed in range(2026,2031 if pct else 2027):
            rows.append(dict(kind="random",extra_pct=pct,seed=seed,macro_f1=.8-pct/100))
    return rows


class SeedTests(unittest.TestCase):
    def test_protocol_weights(self):
        m = metrics(grid())
        self.assertAlmostEqual(m["outage_mean"],70)
        self.assertAlmostEqual(m["outage_minus_clean"],-10)
        self.assertAlmostEqual(m["worst"],70)
        self.assertAlmostEqual(m["random_mean"],55)
        self.assertAlmostEqual(m["extended_mean"],10)
        self.assertAlmostEqual(m["both_tail_24"],10)

    def test_duplicate_condition(self):
        rows = grid()
        rows[2] = rows[1]
        with self.assertRaises(ValueError):
            metrics(rows)

    def test_duplicate_evaluation_mask(self):
        rows = grid()
        rows[-1] = rows[-2]
        with self.assertRaises(ValueError):
            metrics(rows)

    def test_constant_pairwise_delta(self):
        c = paired([2,3,4,5,6],[1,2,3,4,5])
        self.assertEqual(c["wins"],5)
        self.assertEqual(c["sd_pp"],0)
        self.assertEqual(c["lo95_pp"],1)
        self.assertEqual(c["hi95_pp"],1)

    def test_leave_one_out_and_fresh(self):
        c = paired([4,0,1,2,3],[2]*5)
        self.assertAlmostEqual(c["delta_pp"],0)
        self.assertAlmostEqual(c["fresh4_pp"],-.5)
        self.assertAlmostEqual(c["loo_min_pp"],-.5)
        self.assertAlmostEqual(c["loo_max_pp"],.5)
        self.assertEqual((c["wins"],c["ties"],c["losses"]),(2,1,2))
        self.assertAlmostEqual(c["hi95_pp"],1.96324316,places=6)
        with self.assertRaises(ValueError):
            paired([1,2],[3,4])

    def test_unordered_rows(self):
        data = [dict(r,training_seed=s,domain=d,model=a) for s in SEEDS
                for d in DOMAINS for a in ARM_NAMES for r in grid()]
        raw,_,c,_ = summarize(reversed(data),SEEDS)
        self.assertEqual(len(raw),45)
        self.assertTrue(all(t["ties"]==5 for t in c))
        with self.assertRaises(ValueError):
            summarize(data[:-1],SEEDS)


if __name__=="__main__":
    unittest.main()
