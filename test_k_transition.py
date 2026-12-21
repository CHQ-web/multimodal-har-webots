import unittest
from report_k_transition import persistence
from transition_metrics import confirm


class TestKTransition(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(persistence([0]+[2]*23),0)
        self.assertEqual(persistence([2]*8+[1]+[2]*15),8)
        self.assertEqual(persistence([2]*32),24)

    def test_confirm_and_relapse(self):
        self.assertEqual(confirm([1]*3+[2]*29,1,32),2)
        self.assertEqual(confirm([0]*30+[1]*2,1,32),32)
        self.assertEqual(confirm([2]*8+[1]*16,1,24),10)


if __name__=="__main__":
    unittest.main()
