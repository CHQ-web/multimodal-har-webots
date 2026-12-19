"""Run and verify two frozen Open-ScientistTwo development replays."""
from datetime import datetime
from pathlib import Path
import shutil
from real_data import BASE,checksum,write_json
from replay_ost_safer import engine,HERE,REV,OST
from safer_quality import read,require

PREVIOUS = BASE/"results/semantic2d_reliability_v1/run_20261219_003143_779919"
RGB = BASE/"processed/semantic2d_rgb_v1"
ROOT = BASE/"processed/semantic2d_windows_v1"


def inputs():
    prev = read(PREVIOUS/"verification.json")
    require(prev["status"]=="PASS" and prev["passes"]==2,"Unverified source")
    config = PREVIOUS/"snapshot/config.json"
    require(checksum(config)==prev["snapshot"]["config.json"],"Config drift")
    files = {k:v for k,v in read(config)["files"].items() if k in ("poses","matches")}
    for name in ("pass1","pass2"):
        folder = PREVIOUS/name
        require(checksum(folder/"summary.json")==prev["summary"],"Changed upstream summary")
        h = read(folder/"summary.json")["products"]["decisions.csv"]
        require(checksum(folder/"decisions.csv")==h,"Changed upstream decisions")
    files["decisions"] = dict(path=str(PREVIOUS/"pass1/decisions.csv"),sha=h)
    rgb = read(RGB/"manifest.json")
    require(rgb["sequence"]=="2024-04-04-12-16-41" and rgb["frames"]==13522,"Wrong RGB sequence")
    files["index"] = dict(path=str(RGB/"frames.csv"),sha=rgb["index_sha256"])
    return files,rgb["archive_sha256"]


def verify(root):
    proof = read(root/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2,"Not verified")
    for filename,h in proof["snapshot"].items():
        require(checksum(root/"snapshot"/filename)==h,"Modified snapshot")
    for p in ("pass1","pass2"):
        folder = root/p
        require(checksum(folder/"summary.json")==proof["summary"],"Inconsistent summary")
        for filename,h in read(folder/"summary.json")["products"].items():
            require(checksum(folder/filename)==h,"Modified output "+filename)
    return read(root/"pass1/summary.json")


def run():
    audits = engine(OST.resolve())
    files,archive = inputs()
    root = ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst = root/"snapshot"
    dst.mkdir(parents=True)
    print("Output",root,flush=True)
    for name in ("real_data.py","ost_semantic_windows/eval.py","ost_semantic_windows/model.py"):
        shutil.copyfile(HERE/name,dst/Path(name).name)
    write_json(dst/"config.json",dict(files=files,engine=REV,development_only=True,archive_sha256=archive))
    write_json(dst/"task_spec.json",dict(title="Semantic2D track continuity and coverage",
               primary_metric="windows",higher_is_better=True,eval_timeout=900))
    lock = audits.hashes(dst)
    hashes = {p.name:checksum(p) for p in dst.iterdir()}
    for i in (1,2):
        print("Open-ScientistTwo replay",i,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        require(hashes=={p.name:checksum(p) for p in dst.iterdir()},"Snapshot changed")
        if i==1:
            first = result
        require(first==result==read(root/f"pass{i}/summary.json"),"Replay mismatch")
    write_json(root/"verification.json",dict(status="PASS",passes=2,engine=REV,snapshot=hashes,
               driver=checksum(Path(__file__)),summary=checksum(root/"pass1/summary.json"),verified_for_fusion=False))
    verify(root)
    print("Verified",root)


if __name__=="__main__":
    run()
