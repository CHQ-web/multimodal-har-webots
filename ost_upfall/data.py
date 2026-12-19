import hashlib
import json
from pathlib import Path
import numpy as np


def inputs(folder,split):
    expected={"train":("train",201,214162,range(1,13)),
              "validation":("val",50,53182,range(13,16))}
    partition,count,total,subjects=expected[split]
    cfg=json.loads((folder/"config.json").read_text(encoding="utf8"))
    rows=cfg["items"]
    if len(rows)!=count or sum(int(r["expected_frames"]) for r in rows)!=total:
        raise ValueError("Invalid inventory")
    seen=set()
    for row in rows:
        clip=row["clip"]
        if (row["split"]!=partition or row["subject"] not in {f"Subject{j}" for j in subjects}
                or clip in seen or not clip.startswith(row["subject"]+"_") or not clip.replace("_","").isalnum()):
            raise ValueError("Invalid split or path")
        seen.add(clip)
        path=Path(cfg["root"])/(clip+".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha"]:
            raise ValueError("Modified source: "+clip)
        with np.load(path,allow_pickle=False) as f:
            yield row,dict(f)
