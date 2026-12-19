"""Freeze and replay L1-L5. Optional human labels stay distinct from assistant reviews."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

from real_data import checksum, write_json
from safer_quality import read, require
from replay_ost_safer import HERE, OST, REV, engine
from report_semantic2d_fusion import verify
from semantic2d_blind import OLD, ROOT
from ost_lidar.score import review


def run(human=None):
    audits = engine(OST.resolve())
    paths, _ = verify(OLD)
    cards = ROOT/"blind/cards.json"
    data = read(cards)
    require(data["source"]==checksum(OLD/"verification.json"),"Card source changed")
    for item in data["cases"]:
        require(checksum(cards.parent/f"{item['id']:02d}.jpg")==item["sha256"],"Card changed")
    files = dict(cards=cards,poses=paths["poses"],matches=OLD/"pass1/matches.csv")
    visual = ROOT/"assistant_visual.csv"
    if visual.exists():
        review(visual,cards,"assistant_visual")
        files["assistant_visual"] = visual
    if human:
        review(human,cards,"human")
        files["human"] = human.resolve()
    root = ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst = root/"snapshot"
    dst.mkdir(parents=True)
    print("Output",root,flush=True)
    for name in ("real_data.py","ost_lidar/model.py","ost_lidar/eval.py","ost_lidar/score.py"):
        shutil.copyfile(HERE/name,dst/Path(name).name)
    write_json(dst/"config.json",dict(files={k:dict(path=str(p),sha=checksum(p)) for k,p in files.items()},
               engine=REV,development_only=True))
    write_json(dst/"task_spec.json",dict(title="Semantic2D causal reliability ablations",
               primary_metric="l1_coverage",higher_is_better=True,eval_timeout=900))
    lock = audits.hashes(dst)
    hashes = {f.name:checksum(f) for f in dst.iterdir()}
    for i in (1,2):
        print("Open-ScientistTwo replay",i,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        require(hashes=={p.name:checksum(p) for p in dst.iterdir()},"Snapshot changed")
        if i==1:
            first = result
        folder = root/f"pass{i}"
        require(first==result==read(folder/"summary.json"),"Replay mismatch")
        for name,h in result["products"].items():
            require(checksum(folder/name)==h,"Damaged product")
    require(checksum(root/"pass1/summary.json")==checksum(root/"pass2/summary.json"),"Changed summary")
    write_json(root/"verification.json",dict(status="PASS",engine=REV,passes=2,snapshot=hashes,
               driver=checksum(Path(__file__)),summary=checksum(root/"pass1/summary.json"),
               human_review_included=bool(human),verified_for_fusion=False))
    print("Verified",root)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--human",type=Path)
    run(p.parse_args().human)
