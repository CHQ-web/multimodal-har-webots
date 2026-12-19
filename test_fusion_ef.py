import unittest

import torch
from evaluate_fusion_acef import matched
from train_fusion_ef import temporal_masks, POLICY


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(seed=2026, temporal=POLICY)
        self.visible = torch.ones((1024,32,17),dtype=torch.bool)
        self.order = torch.randperm(1024,generator=torch.Generator().manual_seed(8))

    def mask(self, arm, epoch=1):
        return temporal_masks(self.order,self.visible,self.cfg,epoch,arm)

    def test_contiguous_duration_clean_and_tail(self):
        mask,info = self.mask("E")
        frames = mask.all(dim=2)
        self.assertTrue(torch.equal(mask.any(dim=2), frames))
        width = frames.sum(1)
        self.assertEqual(set(width.tolist()), {0,*range(4,17)})
        self.assertEqual(int(frames[:,-1].sum()),info["tail_windows"])
        for row in frames:
            ids = row.nonzero().flatten()
            if len(ids):
                self.assertEqual(int(ids[-1]-ids[0]+1),len(ids))
        self.assertTrue(torch.equal(mask,self.mask("E")[0]))
        self.assertFalse(torch.equal(mask,self.mask("E",2)[0]))

    def test_pairing_and_expected_fraction(self):
        e, e_info = self.mask("E")
        f, f_info = self.mask("F")
        self.assertEqual(e_info["proposal_sha256"],f_info["proposal_sha256"])
        self.assertLess(f_info["block_windows"],e_info["block_windows"])
        self.assertTrue((f.all(2)<=e.all(2)).all())
        self.assertGreater(int(f.sum()),f_info["block_joints"])
        self.assertEqual(int(e.sum()),e_info["block_joints"])
        for mask in (e,f):
            self.assertLess(abs(mask.float().mean().item()-.2),.025)
        self.visible[:,::2,:5] = False
        for arm, mask in (("E",e),("F",f)):
            self.assertTrue(torch.equal(self.mask(arm)[0],mask & self.visible))

    def test_unpaired_validation_detected(self):
        results = {a:dict(rows=[dict(domain=str(i),extra_pct=0,seed=i,mask_sha256="same",model=a,
                   macro_f1=1.,confusion=[[1,0,0],[0,1,0],[0,0,1]]) for i in range(78)]) for a in "ACEF"}
        self.assertEqual(len(matched("random",results)),312)
        results["E"]["rows"][3]["mask_sha256"] = "changed"
        with self.assertRaises(ValueError):
            matched("random",results)


if __name__=="__main__":
    unittest.main()
