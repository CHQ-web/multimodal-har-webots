import json
import tempfile
import unittest
from pathlib import Path

from ost_lidar.model import gate
from ost_lidar.score import classify, score, review
from real_data import checksum, table


class GateTests(unittest.TestCase):
    def check_gate(self, group, joints=17, distance=4, delta=67000000):
        return gate(group,dict(mask=[1]*joints+[0]*(17-joints)),distance,.12,.28,
                    1000000000+delta,(1,1000000000,4))[0]

    def test_history(self):
        self.assertEqual(self.check_gate("L1",distance=11),"accept")
        self.assertEqual(self.check_gate("L2",distance=11),"range")
        self.assertEqual(self.check_gate("L2",distance=11,delta=300000000),"accept")
        self.assertEqual(self.check_gate("L5",distance=11),"range")
        self.assertEqual(self.check_gate("L5"),"accept")
        with self.assertRaises(ValueError):
            self.check_gate("L5",delta=-1)

    def test_pose(self):
        self.assertEqual(self.check_gate("L2",0),"accept")
        self.assertEqual(self.check_gate("L3",11),"pose")
        self.assertEqual(self.check_gate("L4",11),"pose")
        self.assertEqual(self.check_gate("L4",13,distance=11),"range")
        self.assertEqual(self.check_gate("L4",13),"accept")

    def test_unknown_and_multiple(self):
        self.assertEqual(classify("U",set(),42),"unknown")
        self.assertEqual(classify("N",set(),42),"false_alarm")
        self.assertEqual(classify("AB",{17,42},42),"correct")
        self.assertEqual(classify("AB",{17,42},5),"wrong_cluster")

    def test_mock_review(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            cards = path/"cards.json"
            cards.write_text(json.dumps(dict(cases=[
                dict(id=i,frame=10+i,track_id=i,scan=i,stratum="mock",beams={"A":1,"B":2})
                for i in range(4)])))
            labels = [dict(id=i,source="human",manifest=checksum(cards),label=label)
                      for i,label in enumerate(["AB","U","N","A"])]
            csv = path/"mock.csv"
            table(csv,labels,list(labels[0]))
            preds = {(10+i,i):dict(scan=i,beam=2,L1="accept",L2="range",L3="pose",L4="range",L5="score")
                     for i in range(4)}
            s = score(csv,cards,"human",preds,path/"out.csv")
            self.assertEqual(s["L1"]["evaluated"],3)
            self.assertEqual(s["L1"]["precision"],1/3)
            self.assertEqual(s["L1"]["recall"],1/2)
            self.assertIsNone(s["L2"]["precision"])
            with self.assertRaises(ValueError):
                review(csv,cards,"assistant_visual")
            for item in [labels[0],dict(labels[0],id=5)]:
                table(csv,labels+[item],list(labels[0]))
                with self.assertRaises(ValueError):
                    review(csv,cards,"human")
            for attrs in [dict(label="X"),dict(manifest="bad"),dict(label="UN")]:
                table(csv,[dict(labels[0],**attrs)],list(labels[0]))
                with self.assertRaises(ValueError):
                    review(csv,cards,"human")


if __name__=="__main__":
    unittest.main()
