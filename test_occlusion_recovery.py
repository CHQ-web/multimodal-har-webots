"""Mechanism tests for conservative identity linking and causal missing windows."""
import unittest
import numpy as np
from causal_occlusion_recovery import stitch_tracks,make_window


class Recovery(unittest.TestCase):
    def test_short_unambiguous_break_links_without_new_boxes(self):
        raw=[(i,7,100+i*2,100,160+i*2,260) for i in range(1,6)]+[(7,20,114,100,174,260)]
        out,m,s=stitch_tracks(raw,4)
        self.assertEqual(s['links'],1); self.assertEqual(len({t for _,t,*_ in out}),1)
        self.assertEqual(sorted((f,*b) for f,t,*b in raw),sorted((f,*b) for f,t,*b in out))

    def test_ambiguity_does_not_merge(self):
        raw=[(i,t,100+i*2+shift,100,160+i*2+shift,260) for i in range(1,6) for t,shift in ((1,0),(2,2))]+[(7,3,114,100,174,260)]
        out,m,s=stitch_tracks(raw,4)
        self.assertEqual(s['links'],0); self.assertGreater(s['ambiguous_pairs'],0)

    def test_gap_keeps_missing_joint_mask_and_is_causal(self):
        boxes={i:np.array([100+i*2,100,160+i*2,260],float) for i in range(1,33) if i not in (10,11)}
        j={i:np.ones((17,4),dtype=np.float32) for i in boxes}
        self.assertIsNone(make_window(boxes,j,32)[0])
        w,e=make_window(boxes,j,32,3,6,24)
        self.assertIsNone(e); self.assertEqual(w[2],2); self.assertTrue(np.all(w[0][9:11]==0))
        boxes[33]=np.array([999,999,1000,1000]); j[33]=np.zeros((17,4),dtype=np.float32)
        w2,_=make_window(boxes,j,32,3,6,24); np.testing.assert_array_equal(w[1],w2[1]); np.testing.assert_array_equal(w[0],w2[0])


if __name__=='__main__': unittest.main()
