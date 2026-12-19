"""Frozen scan-to-track development experiment, leaving calibration v1 untouched."""
from datetime import datetime
import shutil
from real_data import BASE,checksum,write_json
from replay_ost_safer import HERE,OST,REV,engine
from safer_quality import read,require
from semantic2d_controls import MODEL_HASH,PAIR_HASH


def run():
    audits = engine(OST.resolve())
    res = BASE/"results"
    c = res/"semantic2d_calibration_v1"
    ctrl = res/"semantic2d_controls_v1"
    vis = res/"semantic2d_crop_ablation_v1"
    raw = BASE/"processed/jrdb_alternative_pilot_v1/semantic2d"
    expected = read(c/"summary.json")["source_hashes"]
    files = dict(model=(c/"summary.json",MODEL_HASH),prior=(c/"pairs_scan_end.csv",PAIR_HASH),
        controls=(ctrl/"errors.csv",read(ctrl/"receipt.json")["errors.csv"]),
        times=(raw/"pairs.csv",expected["pairs.csv"]),scans=(raw/"scans.npz",expected["scans.npz"]),
        poses=(vis/"poses_C.jsonl",read(vis/"summary.json")["sha256"]["poses_C.jsonl"]))
    root = res/"semantic2d_association_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dst = root/"snapshot"
    dst.mkdir(parents=True)
    print("Output",root,flush=True)
    for name in ("real_data.py","semantic2d_calibration.py","ost_semantic2d/eval.py","ost_semantic2d/model.py"):
        shutil.copyfile(HERE/name,dst/(HERE/name).name)
    write_json(dst/"config.json",dict(files={name:dict(path=str(p),sha=h) for name,(p,h) in files.items()},
        engine=REV,development_only=True))
    write_json(dst/"task_spec.json",dict(title="Semantic2D timestamp and geometry diagnostics",
         primary_metric="coverage",higher_is_better=True,eval_timeout=900))
    lock = audits.hashes(dst)
    hashes = {p.name:checksum(p) for p in dst.iterdir()}
    for i in (1,2):
        print("Open-ScientistTwo replay",i,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        require(hashes=={p.name:checksum(p) for p in dst.iterdir()},"Snapshot changed")
        if i==1:
            first = result
            print("Coverage",first["coverage"],flush=True)
        require(result==first==read(root/f"pass{i}/summary.json"),"Replay mismatch")
        for name,h in result["products"].items():
            require(checksum(root/f"pass{i}"/name)==h,"Changed product")
    write_json(root/"verification.json",dict(status="PASS",engine=REV,passes=2,
               snapshot=hashes,driver=checksum(HERE/"run_semantic2d_fusion.py"),
               summary=checksum(root/"pass1/summary.json"),verified_for_fusion=False))
    print("Verified",root)


if __name__=="__main__":
    run()
