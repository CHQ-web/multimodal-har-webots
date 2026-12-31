"""Open-ScientistTwo. Development replay only, with pinned RGB features and W4 results."""
from datetime import datetime
from pathlib import Path
import os
import sys
from run_cross_rise import check,t
from run_semantic_y import FOLDERS,REF,LOCK,checked,ROOT as PRIOR

ROOT=t.RESULTS/"semantic_z"
Y=PRIOR/"run_20261231_144610_470264"
YLOCK="89272dc539beeaba03a7e6157e3f1946adc640c166db0d9fb51799aec4a2057a"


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
    import torch
    from semantic_z_eval import study
    torch.set_num_threads(1)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        meta=study(path,ref,Y)
    code=["run_semantic_z","semantic_z_eval","semantic_z_memory","semantic_z_report","ost_fusion_j/model","ost_fusion_i/model","ost_fusion_gh/model"]
    t.write_json(path/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        reference=YLOCK,seeds=ref["seeds"],device=torch.cuda.get_device_name(0),
        code={k:t.checksum(t.HERE/(k+".py")) for k in code},
        files={p.name:t.checksum(p) for p in sorted(path.iterdir())},**meta))


if __name__=="__main__":
    main()
