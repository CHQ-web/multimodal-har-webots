"""Open-ScientistTwo. Development replay only, with pinned RGB features and W4 results."""
from datetime import datetime
from pathlib import Path
import os
import sys
from run_cross_rise import ROOT as CACHE,check,t

ROOT=t.RESULTS/"semantic_y"
REF=CACHE/"audit_20261230_231203_944092"
LOCK="caaef1691052b90ad97230c65a29e58a5c0e2f2e7aecf1ce77732a4e6cda871a"
FOLDERS=[CACHE/"xrf_20261230_225853_889152",CACHE/"msr_20261230_230146_542709"]


def checked(root,sha):
    v=t.read(t.checked(root/"verification.json",sha))
    t.require(v["status"]=="PASS" and not v["test_used"] and v["engine"]==t.REV,"Source receipt")
    for k,h in v["code"].items():
        t.checked(t.HERE/(k+".py"),h)
    for k,h in v["files"].items():
        t.checked(root/k,h)
    return v


def main():
    if len(sys.argv)==1:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        path=ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        path.mkdir(parents=True)
        print(path,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(path)],
                t.HERE,timeout=1800,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        checked(path,t.checksum(path/"verification.json"))
        print("PASS",path)
        return
    path=Path(sys.argv[2]).resolve()
    t.require(sys.argv[1]=="--worker" and path.parent==ROOT.resolve() and not any(path.iterdir()),"New run")
    anchor=check()
    ref=checked(REF,LOCK)
    t.require(ref["seeds"]==anchor["seeds"],"Seed mismatch")
    for task,p in zip(("xrf","msr"),FOLDERS):
        t.require(checked(p,ref["cache"][task])["source"]==task,"Cache mismatch")
    import torch
    from semantic_y_eval import study
    torch.set_num_threads(1)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        meta=study(path,ref)
    code=["run_semantic_y","semantic_y_eval","semantic_y_policy","semantic_y_report"]
    t.write_json(path/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        reference=LOCK,seeds=ref["seeds"],device=torch.cuda.get_device_name(0),
        code={k:t.checksum(t.HERE/(k+".py")) for k in code},
        files={p.name:t.checksum(p) for p in sorted(path.iterdir())},**meta))


if __name__=="__main__":
    main()
