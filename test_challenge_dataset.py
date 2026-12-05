"""Fast, capture-free checks for challenge scene design and split integrity."""
import unittest
from itertools import product

from generate_challenge_dataset import CASES, RESOLUTIONS, SPLITS, SPLIT_REPLICATES, make_challenge


class ChallengeDesign(unittest.TestCase):
    def test_resolution_is_only_planned_change(self):
        for split, case in product(SPLITS, CASES):
            for rep in range(1, SPLIT_REPLICATES[split] + 1):
                triplet = [make_challenge(case, split, rep, r) for r in RESOLUTIONS]
                comparable = [{k: v for k, v in c.items() if k not in ('scene','lidar_beams')} for c in triplet]
                self.assertEqual(comparable[0], comparable[1]); self.assertEqual(comparable[0], comparable[2])
                self.assertEqual(len({c['scene'] for c in triplet}), 3)

    def test_independent_families_and_label_design(self):
        seeds, families = set(), set()
        for split, case in product(SPLITS, CASES):
            for rep in range(1, SPLIT_REPLICATES[split] + 1):
                c = make_challenge(case,split,rep,360)
                self.assertNotIn(c['seed'], seeds); seeds.add(c['seed'])
                self.assertNotIn(c['resolution_family'], families); families.add(c['resolution_family'])
                self.assertIn(len(c['actors']), (4,5))
                self.assertEqual(len({a['mask_id'] for a in c['actors']}),len(c['actors']))
                self.assertEqual(len({tuple(a['shirt_rgb']) for a in c['actors']}),len(c['actors']))
                if case!='crowded_crossing': self.assertEqual({a['activity'] for a in c['actors']},{'Walking','Standing','Sitting'})
                if case=='degraded_lidar': self.assertEqual(c['dropout']['full_scan_frames'],list(range(44,57)))
                else: self.assertEqual(c['dropout']['full_scan_frames'],[])
        self.assertEqual(len(families),12)


if __name__=='__main__': unittest.main()
