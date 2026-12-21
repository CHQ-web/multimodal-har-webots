"""Train-only real rises, including transitions directly into Walking."""
from pathlib import Path
from datetime import datetime
import sys
from extract_transition_v2 import (BASE, HERE, OST, engine, plan, worker, load_spans, changes,
                                   safe_child, verify, checksum, read, require, write_json)


def train_plan():
    cfg=plan()
    db=read(Path(cfg["manifest"]).with_name("sources.json"))["safer"]
    held={s["subject"] for s in db.values() if s["split"]!="train"}
    catalog={r["rfilename"]:r for r in read(BASE/"manifests/safer_public_metadata.json")["siblings"]}
    folder=BASE/"datasets/SAFER_Activities"
    scenes=[]
    for v in read(BASE/"manifests/safer_pilot.json")["videos"]:
        if v["split"]!="train":
            continue
        scene="safer_train_"+Path(v["video"]).stem
        orig=db[scene]
        require(orig["split"]=="train" and v["subject"]==orig["subject"] and v["subject"] not in held,"Leak")
        path=safe_child(folder,v["annotation"])
        verify(path,catalog[v["annotation"]])
        events=[e for e in changes(load_spans(path)) if e["bridge"]=="getting_up" and e["new"] in (0,1)]
        if events:
            scenes.append(dict(scene=scene,subject=v["subject"],video=str(safe_child(folder,v["video"])),
                       sha=orig["sha256"],annotation=str(path),annotation_sha=checksum(path),events=events))
    return dict(cfg,scenes=scenes,split="train",selector=checksum(Path(__file__)))


if __name__=="__main__":
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]),train_plan)
    else:
        cfg=train_plan()
        dst=BASE/"results/rise_train"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        dst.mkdir(parents=True)
        write_json(dst/"plan.json",cfg)
        print(dst,len(cfg["scenes"]),sum(len(s["events"]) for s in cfg["scenes"]))
        engine(OST.resolve())
        from open_scientisttwo.runner import execute
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(dst)],HERE,timeout=14400)
        require((dst/"receipt.json").exists(),"No extraction receipt")
        print("PASS",dst)
