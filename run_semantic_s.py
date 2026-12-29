"""Local Open-ScientistTwo runner. Only reviewed development data are used."""
from datetime import datetime
from pathlib import Path
import os
import sys
import evaluate_xrf_sitting as t

ROOT=t.RESULTS/"semantic_s"


def main():
    task=sys.argv[1] if len(sys.argv)>1 else "full"
    t.require(task in ("motion","full","timing"),"Expected motion, full or timing")
    if len(sys.argv)<3:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        path=ROOT/datetime.now().strftime(task+"_%Y%m%d_%H%M%S_%f")
        path.mkdir(parents=True)
        print(path,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),task,str(path)],
                t.HERE,timeout=1800,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        t.require(t.read(path/"verification.json")["status"]=="PASS","Incomplete run")
        print("PASS",path)
        return
    path=Path(sys.argv[2]).resolve()
    t.require(path.parent==ROOT.resolve() and not any(path.iterdir()),"Fresh directory required")
    if task=="motion":
        from semantic_s_motion import extract
        code,meta=extract(path)
    else:
        import torch
        from semantic_s_eval import run
        torch.set_num_threads(1)
        with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
            code,meta=run(path,task)
    t.write_json(path/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,task=task,
        code={k:t.checksum(t.HERE/k) for k in ["run_semantic_s.py"]+code},
        files={p.name:t.checksum(p) for p in sorted(path.iterdir())},**meta))


if __name__=="__main__":
    main()
