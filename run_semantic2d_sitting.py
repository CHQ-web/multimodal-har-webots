"""Freeze the CUDA candidates once, then replay the same ablations twice."""
from datetime import datetime
from pathlib import Path
import shutil
from real_data import checksum,write_json
from safer_quality import read,require
from replay_ost_safer import HERE,OST,engine,REV
from semantic2d_sitting_cache import WINDOWS,ROOT,CACHE,REVIEW,PREVIOUS,ASSOC,verify


def upstream(folder):
    proof=read(folder/"verification.json")
    require(proof["status"]=="PASS" and checksum(folder/"snapshot/config.json")==proof["snapshot"]["config.json"]
            and checksum(folder/"pass1/summary.json")==proof["summary"],"Source changed")
    return read(folder/"snapshot/config.json")["files"]


def run():
    audits=engine(OST.resolve())
    ws=verify(WINDOWS)
    base=upstream(ASSOC)
    lidar=upstream(PREVIOUS)
    files={k:lidar[k] for k in ("human","cards","poses")}
    files["meta"]=base["model"]
    files["scans"]=base["scans"]
    conf=read(CACHE/"config.json")
    receipt=read(CACHE/"receipt.json")
    require(conf["version"]==checksum(HERE/"semantic2d_sitting_cache.py") and
            conf["windows"]==ws["products"]["windows.npz"] and conf["cards"]==files["cards"]["sha"]
            and conf["poses"]==files["poses"]["sha"],"Stale cache")
    for name,path,digest in [
            ("windows",WINDOWS/"pass1/windows.npz",ws["products"]["windows.npz"]),
            ("calib",ASSOC/"pass1/summary.json",read(ASSOC/"verification.json")["summary"]),
            ("decisions",PREVIOUS/"pass1/decisions.csv",read(PREVIOUS/"pass1/summary.json")["products"]["decisions.csv"]),
            ("cache",CACHE/"config.json",receipt["config"]),
            ("labels",WINDOWS/"annotations"/REVIEW/"semantic2d_actions_reviewed.csv",REVIEW)]:
        files[name]=dict(path=str(path),sha=digest)
    for name,h in receipt["blocks"].items():
        files[name]=dict(path=str(CACHE/name),sha=h)
    root=ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst=root/"snapshot"
    dst.mkdir(parents=True)
    print("Output",root,flush=True)
    for src,name in [("real_data.py","real_data.py"),("ost_semantic2d/model.py","geometry.py"),
                     ("semantic2d_calibration.py","semantic2d_calibration.py"),("ost_lidar/score.py","score.py"),
                     ("ost_semantic_windows/model.py","window_ops.py"),("ost_sitting/eval.py","eval.py"),
                     ("ost_sitting/model.py","model.py")]:
        shutil.copyfile(HERE/src,dst/name)
    write_json(dst/"config.json",dict(files=files,engine=REV,development_only=True))
    write_json(dst/"task_spec.json",dict(title="Semantic2D context and lower-leg matching",
               primary_metric="sitting_windows",higher_is_better=True,eval_timeout=900))
    hashes={f.name:checksum(f) for f in dst.iterdir()}
    lock=audits.hashes(dst)
    for i in (1,2):
        print("Open-ScientistTwo replay",i,flush=True)
        result=audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        require(hashes=={f.name:checksum(f) for f in dst.iterdir()},"Snapshot changed")
        if i==1:
            first=result
        out=root/f"pass{i}"
        require(result==first==read(out/"summary.json"),"Replay mismatch")
        for name,h in result["products"].items():
            require(checksum(out/name)==h,"Damaged output")
    require(checksum(root/"pass1/summary.json")==checksum(root/"pass2/summary.json"),"Summary mismatch")
    write_json(root/"verification.json",dict(status="PASS",engine=REV,passes=2,snapshot=hashes,
               driver=checksum(Path(__file__)),summary=checksum(root/"pass1/summary.json"),verified_for_fusion=False))
    print("Verified",root)


if __name__=="__main__":
    run()
