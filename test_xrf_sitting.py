"""Small checks independent of the external videos and model weights."""
import unittest
import numpy as np

from report_xrf_sitting import paired, rates


class TestSitting(unittest.TestCase):
    def test_denominator(self):
        r = rates(np.array([0, 1, 2, 2]))
        self.assertEqual((r["sitting_pct"], r["standing_pct"], r["walking_pct"]), (50,25,25))
        for x in (np.array([]), np.array([3]), np.array([-1])):
            with self.assertRaises(ValueError):
                rates(x)

    def test_pairing(self):
        ref = np.array([2,2,2,1])
        j3 = np.array([2,1,1,2])
        ids = np.array(["one","one","one","two"])
        rows, m = paired(ref,j3,ids)
        self.assertEqual(len(rows),2)
        self.assertEqual(m["sitting"]["j3_minus_gcn_pp"],-25)
        self.assertEqual(m["standing"]["j3_minus_gcn_pp"],25)
        self.assertEqual(m["paired_table_gcn_rows_j3_columns"],[[0,0,0],[0,0,1],[0,2,1]])
        self.assertEqual(m["sitting"]["equal_subject_gcn_pct"],50.)
        self.assertAlmostEqual(m["sitting"]["equal_subject_j3_pct"],200/3)
        self.assertEqual(m["sitting"]["j3_lower"],1)
        self.assertEqual(m["sitting"]["j3_higher"],1)
        with self.assertRaises(ValueError):
            paired(ref,j3[:-1],ids)

    def test_tied_predictions_and_bootstrap(self):
        predictions = np.array([1,0,2,2])
        _, m = paired(predictions,predictions,np.array(["A","B","C","C"]))
        for name in ("sitting","standing"):
            self.assertEqual(m[name]["same"],3)
            self.assertEqual(m[name]["paired_subject_bootstrap95_pp"],[0,0])


if __name__=="__main__":
    unittest.main()
