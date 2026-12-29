"""Local Open-ScientistTwo Q diagnostic. Separate immutable outputs for each replay."""
from datetime import datetime
from pathlib import Path
import sys
import os
from evaluate_xrf_sitting import HERE, RESULTS, REV, OST, engine, require, checksum, write_json

ROOT = RESULTS/"semantic_q"
TASKS = {"radar":"semantic_q_radar.py","warning":"semantic_q_warning.py"}


def worker(folder,task):
    import cv2
    from semantic_q_radar import plans
    cv2.setNumThreads(1)
    scenes,geo,dy = plans()
    if task=="radar":
        from semantic_q_radar import run
        run(folder,scenes,geo,dy)
    else:
        from semantic_q_warning import run
        run(folder,scenes)
    code = ["run_semantic_q.py","semantic_q_radar.py","semantic_q_features.py",
            "semantic_p4.py","semantic_fusion_heads.py","rise_features.py","ost_semantic2d/model.py"]
    if task=="warning":
        code.append(TASKS[task])
    write_json(folder/"verification.json",dict(status="PASS",task=task,engine=REV,
        test_used=False,development_only=True,shift_px=dy,
        code={n:checksum(HERE/n) for n in code},
        files={p.name:checksum(p) for p in sorted(folder.iterdir())}))


if __name__=="__main__":
    task = sys.argv[1]
    require(task in TASKS,"Select radar or warning")
    if len(sys.argv)==2:
        engine(OST.resolve())
        from open_scientisttwo.runner import execute
        folder = ROOT/datetime.now().strftime(task+"_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        print(folder,flush=True)
        env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),task,str(folder)],HERE,timeout=1800,env=env)
        require((folder/"verification.json").is_file(),"Missing verification")
        print("PASS",folder)
    else:
        folder = Path(sys.argv[2]).resolve()
        require(folder.parent==ROOT.resolve() and not any(folder.iterdir()),"Invalid output directory")
        worker(folder,task)
