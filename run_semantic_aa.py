"""Open-ScientistTwo. Development replay only, with pinned RGB features and W4 results."""
from datetime import datetime
from pathlib import Path
import os
import sys
from run_cross_rise import check,t
from run_semantic_z import ROOT as PREVIOUS
from run_semantic_y import FOLDERS,REF,LOCK,checked,ROOT as PRIOR

ROOT=t.RESULTS/"semantic_aa"
Y=PRIOR/"run_20261231_144610_470264"
YLOCK="89272dc539beeaba03a7e6157e3f1946adc640c166db0d9fb51799aec4a2057a"


Z=PREVIOUS/"run_20261231_145736_351797"
DIAG=PREVIOUS/"diagnosis_20261231_150204_460959"
ZLOCK="b97ff6fc3b0d43c369f61b71648da438f777ee2ff3cf3c71eef56e2323f03615"
DLOCK="8f82b832718119868fdcb60e5a6ca5b50a0aba281b98100d5585e79fe8ad7263"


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
    y=checked(Y,YLOCK)
    t.require(y["reference"]==LOCK and y["seeds"]==anchor["seeds"],"Y lineage")
    ref=checked(REF,LOCK)
    t.require(ref["seeds"]==anchor["seeds"],"Seed mismatch")
    for task,p in zip(("xrf","msr"),FOLDERS):
        t.require(checked(p,ref["cache"][task])["source"]==task,"Cache mismatch")
    z=checked(Z,ZLOCK)
    d=t.read(t.checked(DIAG/"verification.json",DLOCK))
    t.require(z["reference"]==YLOCK and z["seeds"]==y["seeds"] and d["source"]==ZLOCK
              and d["status"]=="PASS" and not d["test_used"] and d["engine"]==t.REV,"Z lineage")
    t.checked(DIAG/"paired.csv",d["files"]["paired.csv"])
    t.checked(t.HERE/"diagnose_semantic_z.py",d["script"])
    import torch
    from semantic_aa_eval import study
    torch.set_num_threads(1)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        meta=study(path,ref,Z,DIAG)
    code=["run_semantic_aa","semantic_aa_eval","semantic_aa_policy","semantic_aa_report",
          "semantic_s_policy","semantic_t_policy","semantic_v_policy","semantic_y_report","semantic_y_policy"]
    t.write_json(path/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        reference=ZLOCK,diagnostic=DLOCK,seeds=ref["seeds"],device=torch.cuda.get_device_name(0),
        code={k:t.checksum(t.HERE/(k+".py")) for k in code},
        files={p.name:t.checksum(p) for p in sorted(path.iterdir())},**meta))


if __name__=="__main__":
    main()
