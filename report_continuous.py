"""Five-seed audit on a complete SAFER validation recording after online inference."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from continuous_safer import t,ARMS,videos,weights,motion,predictor,predict,phase_features,score
from rise_stability import run
from continuous_metrics import blocks,truth,metrics,boundaries
from extract_transition_v2 import load_spans,TAGS


@torch.no_grad()
def replay(stream,models,m4,heads,phase):
    windows=[]
    lengths=[]
    for ix in blocks(stream["tid"]>=0,stream["tid"]):
        if len(ix)>=32:
            windows.append(ix[np.arange(len(ix)-31)[:,None]+np.arange(32)])
            lengths.append(len(ix)-31)
    ix=np.vstack(windows)
    z=stream["x"][ix]
    b=motion(stream["box"])[ix]
    b[:,0,:2]=0
    u,v=torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4]=0
    logits=np.stack([predictor(c)(u,v) for c in models])
    raw,d=predict(z,b,logits,m4,heads)
    h=score(phase_features(z,b),phase)
    t.require(np.isfinite(logits).all() and np.isfinite(h).all() and np.isfinite(d).all(),"Bad predictions")
    pred=np.full((len(models),3,len(stream["tick"])),-1,dtype=np.int8)
    ends=ix[:,-1]
    for j in range(len(models)):
        pred[j,0,ends]=raw[0,j]
        start=0
        for size in lengths:
            sl=slice(start,start+size)
            for k,arm in enumerate(ARMS[1:],1):
                pred[j,k,ends[sl]]=run(raw[1,j,sl],raw[2,j,sl],d[:,sl].T,h[sl],arm)
            start+=size
    delta=pred[0].T!=stream["pred"]
    t.require(not delta.any(),f"Mismatch {delta.sum(0)} at {np.flatnonzero(delta.any(1))[:20]}")
    return pred


def worker(root,out):
    done=t.read(root/"done.json")
    cfg=t.read(t.checked(root/"config.json",done["config"]))
    t.require(not done["test_used"] and cfg["engine"]==t.REV and cfg["arms"]==ARMS,"Wrong run")
    scene=videos()[cfg["index"]]
    t.require(scene["sha"]==cfg["sha"] and scene["scene"]==cfg["scene"],"Different source")
    with np.load(t.checked(root/"stream.npz",done["sha"])) as f:
        d=dict(f)
    t.require(len(d["pts"])==done["frames"] and np.array_equal(d["tick"],np.arange(done["frames"]))
              and (np.diff(d["pts"])>0).all() and np.max(abs(d["pts"]-40*d["tick"]))<1,"Timeline")
    models,*params=weights()
    t.require(models[0]["training_seed"]==cfg["seed"],"Online seed changed")
    # Importing rfdetr.detr in the online worker sets high (TF32 on Ampere+).
    torch.set_float32_matmul_precision(cfg.get("precision","high"))
    pred=replay(d,models,*params)
    spans=load_spans(t.checked(scene["annotation"],scene["annotation_sha"]))
    y,seg=truth(d["pts"],[(a,b,TAGS[name]) for a,b,name in spans if name in TAGS])
    np.savez_compressed(out/"predictions.npz",pred=pred,y=y,segment=seg)
    rows=[]
    event_rows=[]
    matrices={}
    for j,c in enumerate(models):
        for k,arm in enumerate(ARMS):
            info=dict(arm=arm,seed=c["training_seed"])
            p=pred[j,k]
            r=metrics(p,y,seg,d["tid"])
            matrices[f"{arm}_{info['seed']}"]=r.pop("confusion")
            rows.append(dict(**info,**r))
            for event in boundaries(p,d["pts"],d["tid"],scene["events"]):
                event_rows.append(dict(**info,**event))
    t.write_rows(out/"per_seed.csv",rows)
    t.write_rows(out/"events.csv",event_rows)
    t.write_json(out/"confusion.json",matrices)
    means=[]
    for arm in ARMS:
        sub=[r for r in rows if r["arm"]==arm]
        means.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in sub])) for k in sub[0] if k not in ("arm","seed")}))
    t.write_rows(out/"summary.csv",means)
    valid=d["pred"][:,0]>=0
    t.write_json(out/"timing.json",dict(**done,output_frames=int(valid.sum()),untracked=int((d["count"]==0).sum()),
        ambiguous=int((d["count"]>1).sum()),warmup=int(((d["tid"]>=0)&~valid).sum()),
        uninterrupted_outputs=sum(1 for ix in blocks(valid,d["tid"])),
        ms_median=float(np.median(d["ms"])),ms_p95=float(np.percentile(d["ms"],95)),
        valid_ms_median=float(np.median(d["ms"][valid])),valid_ms_p95=float(np.percentile(d["ms"][valid],95))))
    t.write_json(out/"verification.json",dict(status="PASS",test_used=False,engine=t.REV,
        matched=done["frames"]*3,precision=torch.get_float32_matmul_precision(),
        source=cfg["sha"],stream=done["sha"],online_script=cfg["script"],
        annotation=scene["annotation_sha"],arms=ARMS,seeds=[c["training_seed"] for c in models],
        code={f:t.checksum(t.HERE/f) for f in ("report_continuous.py","continuous_metrics.py","rise_features.py",
              "rise_stability.py","continuous_safer.py","prepare_safer_windows.py","evaluate_m.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(root,Path(sys.argv[2]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=root/datetime.now().strftime("audit_%Y%m%d_%H%M%S")
        out.mkdir()
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root),str(out)],t.HERE,timeout=3600)
        t.require((out/"verification.json").exists(),"Incomplete replay")
        print("PASS",out)
