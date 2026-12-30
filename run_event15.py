"""Local Open-ScientistTwo diagnostic of one locked validation transition."""
from datetime import datetime
from pathlib import Path
import os
import sys
import evaluate_xrf_sitting as t

ROOT=t.RESULTS/"event15"
V=t.RESULTS/"semantic_v/full_20261230_142628_210962"
LOCK="e7bd179bb0f3faba872c4736f79ec1423be95b1c92585f85ebd355f69e021011"


def main():
    task=sys.argv[1]
    t.require(task in ("source","replay"),"source or replay")
    if len(sys.argv)==2:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        folder=ROOT/datetime.now().strftime(task+"_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        print(folder,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),task,str(folder)],
                t.HERE,timeout=1200,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        t.require(t.read(folder/"verification.json")["status"]=="PASS","Missing receipt")
        print("PASS",folder)
        return
    folder=Path(sys.argv[2]).resolve()
    t.require(folder.parent==ROOT.resolve() and not any(folder.iterdir()),"New folder required")
    ref=t.read(t.checked(V/"verification.json",LOCK))
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["engine"]==t.REV,"V reference")
    for k,h in ref["code"].items():
        t.checked(t.HERE/k,h)
    for k,h in ref["files"].items():
        t.checked(V/k,h)
    import torch
    torch.set_num_threads(1)
    if task=="source":
        from event15_source import audit
        with torch.no_grad():
            meta=audit(folder)
        scripts=["prepare_safer_windows","association_variants","causal_occlusion_recovery"]
    else:
        from event15_replay import replay
        with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
            meta=replay(folder,ref)
        scripts=["rise_stability","semantic_fusion_heads","semantic_s_policy","m_features","continuous_safer"]
    scripts+=["run_event15","event15_source","event15_"+task]
    t.write_json(folder/"verification.json",dict(status="PASS",task=task,engine=t.REV,
        test_used=False,reference=LOCK,code={s:t.checksum(t.HERE/(s+".py")) for s in scripts},
        files={p.name:t.checksum(p) for p in sorted(folder.iterdir())},**meta))


if __name__=="__main__":
    main()
