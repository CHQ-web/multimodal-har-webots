"""Open-ScientistTwo entry for frozen cross-person, cross-setting development replay."""
from datetime import datetime
from pathlib import Path
import os
import sys
import evaluate_xrf_sitting as t

ROOT=t.RESULTS/"cross_rise"
BASE=t.RESULTS.parent
SHORT=t.RESULTS/"semantic_x/full_20261230_222334_305591"
LONG=t.RESULTS/"semantic_x/stream_20261230_222426_121772"
EXTRA=t.RESULTS/"semantic_x/check_20261230_222808_003150"
LOCK="909735db947960493deba3c82bb536f00e29e096e7dd2bdecd29f1e50fcebad9"


def check():
    c=t.read(t.checked(EXTRA/"verification.json",LOCK))
    t.checked(t.HERE/"check_semantic_x.py",c["script"])
    a=t.read(t.checked(SHORT/"verification.json",c["short"]))
    b=t.read(t.checked(LONG/"verification.json",c["stream"]))
    for p,r in ((SHORT,a),(LONG,b),(EXTRA,c)):
        t.require(r["status"]=="PASS" and r["engine"]==t.REV and not r["test_used"],"Baseline receipt")
        for k,h in r.get("code",{}).items():
            t.checked(t.HERE/k,h)
        for k,h in r["files"].items():
            t.checked(p/k,h)
    return a


def main():
    task=sys.argv[1]
    t.require(task in ("xrf","msr","audit"),"Task")
    if "--worker" not in sys.argv:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        path=ROOT/datetime.now().strftime(task+"_%Y%m%d_%H%M%S_%f")
        path.mkdir(parents=True)
        print(path,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),task,"--worker",str(path),*sys.argv[2:]],
                t.HERE,timeout=3600,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        t.require(t.read(path/"verification.json")["status"]=="PASS","No receipt")
        print("PASS",path)
        return
    path=Path(sys.argv[3]).resolve()
    t.require(path.parent==ROOT.resolve() and not any(path.iterdir()),"Fresh directory")
    ref=check()
    import torch
    torch.set_num_threads(1)
    scripts=["run_cross_rise","cross_rise_sources"]
    with torch.no_grad():
        if task=="audit":
            from cross_rise_eval import audit
            scripts+=["cross_rise_eval","cross_rise_labels","cross_rise_report"]
            with torch.cuda.stream(torch.cuda.Stream()):
                meta=audit(path,ref,[Path(v).resolve() for v in sys.argv[4:]])
        else:
            from cross_rise_sources import extract
            scripts+=["association_variants","prepare_safer_windows","causal_occlusion_recovery"]
            meta=extract(path,task)
    t.write_json(path/"verification.json",dict(status="PASS",task=task,engine=t.REV,test_used=False,
         reference=LOCK,code={s:t.checksum(t.HERE/(s+".py")) for s in scripts},
         files={p.name:t.checksum(p) for p in sorted(path.iterdir()) if p.is_file()},**meta))


if __name__=="__main__":
    main()
