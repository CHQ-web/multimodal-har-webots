"""Separate validation-only check during getting_up, before the Standing label."""
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import torch
from evaluate_m import T,t,predictor,inputs
from extract_transition_v2 import plan,worker


def onset_plan():
    cfg=plan()
    events=t.read(t.checked(T/"events.json",t.read(T/"verification.json")["files"]["events.json"]))
    kept=[]
    for s in cfg["scenes"]:
        selected=[dict(e,boundary=(e["old_stop"]+39)//40) for e in events
                  if e["scene"]==s["scene"] and e["action"]=="Sitting->Standing" and e["bridge"]=="getting_up"]
        if selected:
            kept.append(dict(s,events=selected))
    t.require(sum(len(s["events"]) for s in kept)==6,"Changed cohort")
    return dict(cfg,scenes=kept,onset= t.checksum(Path(__file__)))


@torch.no_grad()
def score(root):
    cfg=onset_plan()
    receipt=t.read(root/"receipt.json")
    t.require(t.read(root/"plan.json")==cfg and receipt["plan"]==t.checksum(root/"plan.json"),"Plan mismatch")
    rows=[]
    xs,ms=[],[]
    for scene in cfg["scenes"]:
        path=root/(scene["scene"]+".npz")
        with np.load(t.checked(path,receipt["files"][path.name]["sha"])) as f:
            d=dict(f)
        for e in scene["events"]:
            i=int(np.searchsorted(d["pts"],e["old_stop"]-1e-4))
            sl=slice(i-31,i+8)
            valid=(i>=31 and i+8<=len(d["pts"]) and d["pts"][i+7]<e["start"]
                and np.all(np.diff(d["tick"][sl])==1) and np.all(d["count"][sl]==1)
                and len(set(d["tid"][sl]))==1 and d["tid"][i]>=0
                and np.sum(d["x"][sl,:,3].sum(1)>=6)>=32)
            rows.append(dict(event=e["event"],valid=bool(valid),prior_context_ms=e["old_stop"]-e["old_start"]))
            if not valid:
                continue
            box=d["box"][sl].astype(np.float32)
            center=(box[:,:2]+box[:,2:])/2
            m=np.column_stack([np.diff(center,axis=0,prepend=center[:1])/[1280,720],
                               (box[:,2:]-box[:,:2])/[1280,720],np.ones(39)]).astype(np.float32)
            for j in range(8):
                ms.append(m[j:j+32].copy())
                ms[-1][0,:2]=0
                xs.append(d["x"][sl][j:j+32])
    t.write_rows(root/"coverage.csv",rows)
    t.require(len(xs)>0,"No valid onset windows")
    z,b=np.stack(xs),np.stack(ms)
    u,v=torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4]=0
    models=[c for c in inputs()[0]["models"] if c["group"]=="K3"]
    logits=np.stack([predictor(c)(u,v) for c in models])
    np.savez_compressed(root/"early.npz",X=z,motion=b,logits=logits,
                        events=[r["event"] for r in rows if r["valid"]],seeds=[c["training_seed"] for c in models])
    t.write_json(root/"onset.json",dict(test_used=False,sha=t.checksum(root/"early.npz"),receipt=t.checksum(root/"receipt.json")))


if __name__=="__main__":
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        worker(root,onset_plan)
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            score(root)
    else:
        root=t.RESULTS/"rise_onset"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        root.mkdir(parents=True)
        print(root,flush=True)
        t.write_json(root/"plan.json",onset_plan())
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root)],t.HERE,timeout=3600)
        t.require((root/"onset.json").exists(),"No onset verification")
        print("PASS",root)
