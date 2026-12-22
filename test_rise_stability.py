import unittest
import numpy as np
from rise_stability import run
from evaluate_stability import windows
from evaluate_m import rolling,CASES


class TestStability(unittest.TestCase):
    def test_causal(self):
        rng=np.random.default_rng(2026)
        a=rng.integers(0,3,90)
        b=rng.integers(0,2,90)
        b[a==2]=2
        signals=rng.normal(1,2,(90,3))
        signals[:,2]=1
        phase=rng.normal(size=90)
        for arm in ("N3","N4","N5"):
            p=run(a,b,signals,phase,arm)
            np.testing.assert_array_equal(p==2,b==2)
            for n in range(1,90):
                np.testing.assert_array_equal(p[:n],run(a[:n],b[:n],signals[:n],phase[:n],arm))

    def test_latch_and_reset(self):
        weak=np.zeros(10,dtype=int)
        strong=np.array([1,1,1,0,1,2,0,0,0,0])
        weak[5]=2
        signals=np.tile([2,2,1],(10,1))
        phase=np.ones(10)
        self.assertEqual(run(weak,strong,signals,phase,"N4").tolist(),[0,1,1,1,1,2,0,0,0,0])
        self.assertEqual(run(weak,strong,signals,phase,"N5").tolist(),weak.tolist())

    def test_windows(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(3,69,17,4))
        b=rng.normal(size=(3,69,5))
        for source,n in CASES:
            ref=rolling(x[:,5:],b[:,5:],source,n)
            for z,y in zip(windows(x,b,source,n),ref[:2]):
                np.testing.assert_array_equal(z[np.arange(len(z))%38>=5],y)


if __name__=="__main__":
    unittest.main()
