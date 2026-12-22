"""N3-N5 causal replay with real warm-up. Development only."""
from pathlib import Path
import csv
import sys
from datetime import datetime
import numpy as np
import torch
from evaluate_m import t,T,inputs,CASES,rolling,predictor
from evaluate_rises import M
from rise_features import predict
from rise_stability import train_phase,extend
from stability_metrics import report

C=t.RESULTS/"rise_train/run_20261222_010442/comparison_20261222_012102"
E=t.RESULTS/"rise_onset/run_20261222_011058"
ARMS=["M4","N1","N2","N3","N4","N5"]


def history(root,events,X,B):
    receipt=t.read(root/"receipt.json")
    t.require(not receipt["test_used"],"Test forbidden")
    x=np.pad(X,((0,0),(5,0),(0,0),(0,0)))
    b=np.pad(B,((0,0),(5,0),(0,0)))
    skips=[]
    labels=[]
    for i,e in enumerate(events):
        if e.get("kind")=="stable":
            skips.append(5)
            labels.append([False]*6)
            continue
        path=root/(e["scene"]+".npz")
        with np.load(t.checked(path,receipt["files"][path.name]["sha"])) as f:
            d=dict(f)
        j=int(np.searchsorted(d["pts"],int(e["start"])-1e-4))
        t.require(np.array_equal(d["x"][j-32:j+32],X[i]),"Original event mismatch")
        length=0
        for k in range(1,6):
            h=j-32-k
            if h<0 or d["tick"][j]-d["tick"][h]!=32+k or d["count"][h]!=1 or d["tid"][h]!=d["tid"][j]:
                break
            length=k
        skip=5-length
        skips.append(skip)
        labels.append(d["pts"][j-6:j]>=int(e["old_stop"])-1e-4)
        if length:
            sl=slice(j-32-length,j-31)
            box=d["box"][sl].astype(np.float32)
            x[i,skip:5]=d["x"][sl][:-1]
            c=(box[:,:2]+box[:,2:])/2
            b[i,skip:6,:2]=np.diff(c,axis=0,prepend=c[:1])/[1280,720]
            b[i,skip:6,2:4]=(box[:,2:]-box[:,:2])/[1280,720]
            b[i,skip:6,4]=1
    return x,b,skips,np.asarray(labels)


def windows(x,b,kind,n):
    z,m=x.copy(),b.copy()
    if n:
        lo,hi=37-n//2,37+n//2
        z[:,lo:hi]=0
        if kind=="both":
            m[:,lo:hi]=0
            m[:,hi,:2]=0
    ids=np.arange(38)[:,None]+np.arange(32)
    a=z[:,ids].reshape(-1,32,17,4)
    d=m[:,ids].reshape(-1,32,5)
    d[:,0,:2]=0
    return a,d


@torch.no_grad()
def worker(out):
    proof=t.read(C/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"] and proof["engine"]==t.REV,"Wrong reference")
    def checked(k):
        return t.checked(C/k,proof["files"][k])
    with checked("selection.csv").open(encoding="utf-8-sig") as f:
        train=[e for e in csv.DictReader(f) if e["status"]=="accepted"]
    t.checked(C.parent/"receipt.json",proof["training"])
    with np.load(checked("train_rises.npz")) as d:
        x,b,skip,labels=history(C.parent,train,d["X"],d["motion"])
    t.require(not any(skip) and all(e["bridge"]=="getting_up" for e in train),"Bad phase sample")
    phase=train_phase(x,b,labels)
    t.write_json(out/"phase.json",phase)
    old=t.read(t.checked(M/"verification.json",proof["baseline"]))
    heads=t.read(checked("heads.json"))
    m4=t.read(t.checked(M/"heads.json",old["files"]["heads.json"]))["M4"]
    cfg,data,X,B=inputs()
    events=t.read(t.checked(T/"events.json",old["events"]))
    t.require(not {e["subject"] for e in train}.intersection(set(data["validation"]["subject"])|{e["subject"] for e in events}),"Leak")
    x,b,skip,_=history(Path(cfg["input"]).parent.parent,events,X,B)
    seeds=old["cache"]["seeds"]
    models=[c for c in cfg["models"] if c["group"]=="K3"]
    t.require([c["training_seed"] for c in models]==seeds,"Seed mismatch")
    nets=[predictor(c) for c in models]
    results={}
    phases={}
    with np.load(checked("predictions.npz")) as ref,np.load(t.checked(M.parent/"scores.npz",old["cache"]["sha"])) as scores:
        for kind,n in CASES:
            key=f"event_{kind}_{n}"
            z,m=windows(x,b,kind,n)
            ids=np.arange(len(z))%38<5
            for full,orig in zip((z,m),rolling(X,B,kind,n)[:2],strict=True):
                t.require(np.array_equal(full[~ids],orig),"Changed context")
            u,v=torch.from_numpy(z[ids]).cuda(),torch.from_numpy(m[ids]).cuda()
            v[...,2:4]=0
            logits=np.empty((len(seeds),len(z),3),dtype=np.float32)
            logits[:,ids]=np.stack([net(u,v) for net in nets])
            logits[:,~ids]=scores[key]
            pred,signals=predict(z,m,logits,m4,heads)
            t.require(np.array_equal(pred[:,:,~ids],ref[key]),"Unpaired baseline")
            a,h=extend(pred,signals,z,m,phase,38,skip)
            t.require(np.all((a==2)==(a[0]==2)),"Sitting changed")
            results[key]=a.reshape(len(ARMS),len(seeds),len(events),38)
            phases[key]=h
    with np.load(t.checked(E/"early.npz",proof["onset"]["sha"])) as d:
        pred,sig=predict(d["X"],d["motion"],d["logits"],m4,heads)
        onset,_=extend(pred,sig,d["X"],d["motion"],phase,8,[0]*len(d["events"]))
        onset=onset.reshape(len(ARMS),len(seeds),-1,8)
    np.savez_compressed(out/"labels.npz",onset=onset,**results)
    np.savez_compressed(out/"phase_scores.npz",**phases)
    report(out,results,events,ARMS,seeds,onset,skip)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,arms=ARMS,seeds=seeds,
        baseline=t.checksum(C/"verification.json"),matched=3*len(seeds)*len(events)*33*len(CASES),
        code={k:t.checksum(t.HERE/k) for k in ("rise_stability.py","evaluate_stability.py","stability_metrics.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    if len(sys.argv)==2:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=t.RESULTS/"rise_stability"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=1800)
        t.require((out/"verification.json").exists(),"Missing receipt")
        print("PASS",out)
