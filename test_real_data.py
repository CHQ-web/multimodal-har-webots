"""Offline, non-training checks for the real-data import paths."""
import tempfile
import unittest
import json
import contextlib
import io
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_jrdb import causal_pairs
from prepare_safer_windows import stable_windows, check_features
from real_data import (LAB, OOD, REPO, SPLITS, assign_splits, match_views, normal_id,
                       pilot, segments, prepare, checksum, write_json)


class PreparationTests(unittest.TestCase):
    def test_catalog_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            base=Path(tmp)
            root=base/"datasets/SAFER_Activities"
            names=[f"recording_p{i:03}" for i in range(4)]
            files=[]
            def add(rel, text):
                f=root/rel
                f.parent.mkdir(exist_ok=True,parents=True)
                f.write_text(text,encoding="utf8")
                files.append(dict(rfilename=rel,size=f.stat().st_size,blobId=checksum(f,True)))
            for n in names:
                add(LAB+"Videos/"+n+"_d01.mp4","placeholder")
                add(LAB+"CSVs/"+n+".csv","rec,Action,Start Time,End Time\n0,stand,00:00:00.000,00:00:02.000")
            add(SPLITS[0],"\n".join(n+"_d01.mp4" for n in names[:3]))
            add(SPLITS[1],names[-1]+"_d01.mp4")
            write_json(base/"manifests/safer_public_metadata.json",dict(id=REPO,sha="fixture",siblings=files))
            prepare(base)
            status=json.loads((base/"manifests/data_status.json").read_text(encoding="utf8"))
            self.assertEqual(status["dev_csvs_verified"],3)
            self.assertEqual(status["pilot_verified"],3)
            (root/SPLITS[1]).write_text("changed",encoding="utf8")
            with self.assertRaises(ValueError):
                prepare(base)

    def test_split(self):
        files={}
        for i in range(4):
            name=f"session_p{i:03}"
            files[f"{LAB}CSVs/{name}.csv"]={}
            for view in (1,2):
                files[f"{LAB}Videos/{name}_d0{view}.mp4"]={"size":1}
        files[f"{OOD}CSVs/day_p01.csv"]={}
        files[f"{OOD}Videos/Day_P01_Camera_03.mp4"]={"size":1}
        rows=match_views(files)
        ids=[normal_id(r["video"]) for r in rows if r["role"]=="in_lab"]
        with self.assertRaises(ValueError):
            assign_splits(rows,set(ids[:7]),set(ids[7:]))
        assign_splits(rows,set(ids[:6]),set(ids[6:]))
        self.assertEqual(Counter(r["split"] for r in rows),dict(train=4,validation=2,test=2,external_test=1))
        picked=pilot(rows,{r["annotation"]:[[0,1600,1]] for r in rows},3)
        self.assertEqual(len(picked),3)
        self.assertEqual({r["split"] for r in picked},{"train","validation"})
        self.assertEqual(len({r["recording"] for r in picked}),3)

    def test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"labels.csv"
            path.write_text("session,Action,Start Time,End Time\n"
                            "1,walk,00:00:00.000,00:00:01.280\n"
                            "2,sitting down,00:00:01.280,00:00:05.000\n"
                            "3,sit,00:00:05.000,00:00:07.000\n"
                            "4,stand,00:00:06.800,00:00:08.800\n"
                            "5,stand,00:00:09.000,00:00:10.000\n"
                            "6,stand,00:00:10.000,00:00:12.000\n",encoding="utf8")
            self.assertEqual(segments(path),[[0,1280,0],[10000,12000,1]])

    def test_training_gate(self):
        from check_real_training import check
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=root/"manifests/safer_pilot.json"
            write_json(manifest,dict(videos=[]))
            self.assertFalse(check(root)["ready"])
            splits=("train","validation")
            write_json(manifest,dict(videos=[
                dict(video=LAB+"Videos/"+split+".mp4",subject=split,split=split,available=True)
                for split in splits]))
            digest=checksum(manifest)
            out=root/"processed/safer"/digest[:16]
            out.mkdir(parents=True)
            spec=dict(classes=["Walking","Standing","Sitting"],test_used=False,
                      pilot_sha256=digest,splits={})
            for split in splits:
                path=out/f"{split}.npz"
                np.savez_compressed(path,X=np.ones((3,32,17,4),np.float32),
                                    motion=np.ones((3,32,5),np.float32),y=np.arange(3),
                                    scene=[f"safer_{split}_{split}"]*3,subject=[split]*3)
                spec["splits"][split]=dict(sha256=checksum(path))
            write_json(out/"windows.json",spec)
            self.assertTrue(check(root)["ready"])
            spec["test_used"]=True
            write_json(out/"windows.json",spec)
            with self.assertRaises(ValueError):
                check(root)

    def test_scan_age(self):
        idx,age=causal_pairs([.9,1.01,1.039,1.2],[1.,1.04],50)
        np.testing.assert_array_equal(idx,[-1,0,0,-1])
        np.testing.assert_allclose(age,[np.nan,10,39,np.nan])
        with self.assertRaises(ValueError):
            causal_pairs([1,0],[1.],50)

    def test_windows(self):
        p={"raw_track_id":17,"box":[10,10,50,100],
           "recovered":{"keypoints":[[28,60]]*17,"scores":[.9]*17}}
        records={i:(40*i,[p]) for i in range(32)}
        records[3]=(120,[])
        def run():
            return list(stable_windows(records,[[0,1280,2]],8,Counter()))
        x,m,y,tid,end=run()[0]
        check_features(x[None],m[None])
        self.assertEqual((y,tid,end),(2,17,31))
        self.assertEqual(m[3,4],0)
        records[4]=(160,[dict(p,raw_track_id=42)])
        self.assertFalse(run())
        records[4]=(160,[p,p])
        self.assertFalse(run())
        records[4]=(160,[p])
        self.assertFalse(list(stable_windows(records,[[0,1250,2]],8,Counter())))


if __name__=="__main__":
    unittest.main()
