"""Synthetic checks for mixed clocks, dropped poses and identity joins."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
import json

import numpy as np

from check_semantic2d_extraction import check_pose
import extract_semantic2d as visual
from preview_semantic2d import clips


class SemanticVisualTests(unittest.TestCase):
    def test_native_clock_and_first_missing_scan(self):
        origin = 1712247401382238190
        stats = {"frames_with_tracks": 0, "frames_with_6_joints": 0}
        poses = io.StringIO()

        def associate(item, tracker, i, fps, writers, stats):
            writers[-1].write(json.dumps(dict(frame=i, timestamp_s=i/fps, tracks=[])))

        with patch.object(visual, "associate", associate):
            for i, age in enumerate((0, 134000003)):
                row = dict(frame=str(i), rgb_ns=str(origin+age), arrival_ns=str(origin+age+17),
                           scan_index=str(-1 if i == 0 else 4))
                visual.track({}, None, row, 15, origin, (None, None, poses), stats)
        first, second = map(json.loads, poses.getvalue().splitlines())
        self.assertEqual(first["scan_index"], -1)
        self.assertEqual(second["timestamp_s"], .134000003)
        self.assertEqual(second["rgb_ns"], origin + 134000003)
        self.assertEqual(second["arrival_ns"], origin + 134000020)

    def test_last_batch_cache(self):
        items = [dict(boxes=np.zeros((0, 4)), confidence=np.zeros(0),
                      keypoints=np.zeros((i, 17, 2)), scores=np.zeros((i, 17))) for i in range(2)]
        with TemporaryDirectory() as folder:
            target = Path(folder) / "last.npz"
            with patch.object(visual, "predict", return_value=items), patch.object(
                    visual, "decode", return_value=np.zeros((360, 640, 3), np.uint8)):
                list(visual.observations(target, None, [{}, {}], None))
            cached = list(visual.observations(target, None, [{}, {}], None))
            self.assertEqual([x["scores"].shape for x in cached], [(0, 17), (1, 17)])

    def test_repeated_or_unknown_pose(self):
        item = dict(keypoints=np.ones((1, 17, 2)), scores=np.full((1, 17), .5))
        record = dict(keypoints=item["keypoints"][0].tolist(), scores=[.5]*17,
                      mask=[1]*17, valid_joints=17, source="full")
        used = set()
        check_pose(record, item, used)
        with self.assertRaises(ValueError):
            check_pose(record, item, used)
        with self.assertRaises(ValueError):
            check_pose(dict(record, source="missing"), item, set())
        with self.assertRaises(ValueError):
            check_pose(dict(record, valid_joints=6), item, set())

    def test_review_clips_are_disjoint(self):
        data = [dict(timestamp_s=i/15, tracks=[dict(valid_joints=12 if 120 <= i < 240 else 0)])
                for i in range(500)]
        parts = clips(data)
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[1][1], 120)
        used = [i for _, a, b in parts for i in range(a, b)]
        self.assertEqual(len(set(used)), len(used))


if __name__ == "__main__":
    unittest.main()
