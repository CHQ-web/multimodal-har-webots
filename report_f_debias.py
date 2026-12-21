"""Score shared inference outputs after model selection. The held-out split is never read."""
import base64
import hashlib
from pathlib import Path
import sys
import zlib

import numpy as np
from evaluate_f_debias import CONTROL, DIAG, validate, model_root
from train_f_debias import ARMS, REV, checked, checksum, read, require, write_json, write_rows, rows
from evaluate_xrf_sitting import cohort, CLASSES

LEVELS=(10,20,30,40,50)
PARTS=("pose","upper","lower","box","both")


def decode(value,n):
    pred=np.frombuffer(zlib.decompress(base64.b64decode(value,validate=True)),dtype=np.uint8)
    require(pred.size==n and pred.max()<3,"Invalid predictions")
    return pred


def metrics(y,p):
    cm=np.bincount(y.astype(int)*3+p,minlength=9).reshape(3,3)
    denom=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(3),where=denom>0)
    n=int(cm[2].sum()); st=int(cm[1].sum())
    require(n>0,"No Sitting observations")
    return dict(n=len(y),macro_f1=float(f1.mean()) if cm.sum(1).min()>0 else "",
                sit_n=n,sit_correct=int(cm[2,2]),sit_stand=int(cm[2,1]),sit_walk=int(cm[2,0]),
                sit_recall=float(cm[2,2]/n),stand_n=st,stand_sit=int(cm[1,2]),
                false_sit=float(cm[1,2]/st) if st else "",confusion=cm.tolist())


def summary(records,field):
    def avg(names):
        return float(np.mean([records[k][field] for k in names]))
    base=records["clean"][field]
    results={"clean":base}
    for pct in LEVELS:
        results[f"random_{pct}"]=avg([f"random_{pct}_{s}" for s in range(2026,2031)])
    results["random_mean"]=float(np.mean([results[f"random_{p}"] for p in LEVELS]))
    for part in PARTS:
        results[part]=avg([f"{part}_{pos}_{n}" for pos in ("middle","tail") for n in (4,8,16)])
        results[part+"_tail16"]=records[part+"_tail_16"][field]
    results["skeleton18"]=float(np.mean([results[k] for k in PARTS[:3]]))
    results["random_drop_pp"]=100*(base-results["random_mean"])
    results["skeleton_drop_pp"]=100*(base-results["skeleton18"])
    for k in ("height_90","height_110","tracked"):
        if k in records:
            results[k]=records[k][field]
    return results


def reference(pred,external):
    proof=read(CONTROL/"verification.json")
    total=0
    for name in ("F_random.json","F_outage.json"):
        for r in read(checked(CONTROL/name,proof["files"][name]))["rows"]:
            if r["domain"]!="Combined":
                continue
            if "extra_pct" in r:
                key=f"random_{r['extra_pct']}_{r['seed']}" if r["extra_pct"] else "clean"
            else:
                key=f"{r['source']}_{r['position']}_{r['frames']}" if r["frames"] else "clean"
            v=pred[key]["F0"]
            require(hashlib.sha256(v.astype("<i8").tobytes()).hexdigest()==r["prediction_sha256"],
                    "F0 replay mismatch "+key)
            total+=1
    old=read(checked(DIAG/"pass1.json",read(DIAG/"verification.json")["files"]["pass1.json"]))["conditions"]
    for name,key in [("clean","original"),("tracked","tracked_both"),("height_90","h_90"),("height_110","h_110")]:
        require(np.array_equal(external[name]["F0"],old[key]["F"]),"F0 XRF replay mismatch "+name)
    return total


def paired(a,b,people):
    delta=(b==2).astype(int)-(a==2).astype(int)
    groups=np.unique(people)
    counts=np.array([(people==g).sum() for g in groups])
    sums=np.array([delta[people==g].sum() for g in groups])
    ids=np.random.default_rng(2026).integers(0,len(groups),size=(10000,len(groups)))
    ci=np.percentile(100*sums[ids].sum(1)/counts[ids].sum(1),[2.5,97.5])
    return dict(change_pp=100*float(delta.mean()),low_pp=float(ci[0]),high_pp=float(ci[1]),
                gained=int((delta>0).sum()),lost=int((delta<0).sum()),better=int((sums>0).sum()),
                tied=int((sums==0).sum()),worse=int((sums<0).sum()))


def report(out):
    folder=out.parent
    proof=read(out/"inference_receipt.json")
    require(not proof["test_used"] and proof["engine"]==REV,"Wrong receipt")
    checked(folder/"receipt.json",proof["training"])
    for name,h in proof["files"].items():
        checked(out/name,h)
    for name,h in proof["snapshot"].items():
        checked(out/"snapshot"/name,h)
    cfg,models,log=validate(folder)
    require(models==read(out/"snapshot/config.json")["models"],"Model change")
    raw=read(out/"inference.json")["predictions"]
    data=Path(cfg["data"])
    meta=read(checked(data/"windows.json",cfg["windows_sha256"]))
    with np.load(checked(data/"validation.npz",meta["splits"]["validation"]["sha256"])) as a:
        y,domain=a["y"],a["domain"]
    d=cohort()
    pred={}
    for source,n in [("validation",5157),("xrf",112),("xrf_tracked",112)]:
        require(len(raw[source])==58+int(source=="xrf"),"Scenario count")
        pred[source]={k:{a:decode(v,n) for a,v in r["predictions"].items()} for k,r in raw[source].items()}
    verified=reference(pred["validation"],pred["xrf"]) if cfg["frozen_F0"] else 0
    for arm in cfg["arms"]:
        require(np.array_equal(pred["xrf"]["tracked"][arm],pred["xrf_tracked"]["clean"][arm]),
                "Tracking cross-check")
        root=model_root(folder,cfg,arm)
        s=metrics(y,pred["validation"]["clean"][arm])
        require(s["confusion"]==read(root/"metrics.json")["validation"]["confusion_matrix"],"Clean mismatch")
        e=metrics(y,pred["validation"]["clean"][arm+"_10"])
        require(abs(e["macro_f1"]-float(rows(root/"history.csv")[9]["validation_macro_f1"]))<1e-10,
                "Fixed epoch mismatch")
        if arm in ("F1","F3"):
            for source in pred.values():
                for key in ("height_90","height_110"):
                    require(np.array_equal(source["clean"][arm],source[key][arm]),"Size leaked")
    all_rows=[]; overview=[]; fixed=[]; changes=[]; by_window=[]
    for name,labels,idx,source in [("Combined",y,np.ones(len(y),bool),"validation"),
                                   ("SAFER",y,domain=="SAFER","validation"),
                                   ("UP-Fall",y,domain=="UP-Fall","validation"),
                                   ("XRF55",d["y"],np.ones(len(d["y"]),bool),"xrf"),
                                   ("XRF55_tracked",d["y"],np.ones(len(d["y"]),bool),"xrf_tracked")]:
        for arm in cfg["arms"]:
            records={}
            for scenario,outputs in pred[source].items():
                p=outputs[arm]
                stat=metrics(labels[idx],p[idx])
                records[scenario]=stat
                all_rows.append(dict(domain=name,arm=arm,scenario=scenario,**stat))
                if arm+"_10" in outputs:
                    fixed.append(dict(domain=name,arm=arm,scenario=scenario,
                                      **metrics(labels[idx],outputs[arm+"_10"][idx])))
                if source.startswith("xrf"):
                    by_window.extend(dict(domain=name,arm=arm,scenario=scenario,window_id=w,prediction=CLASSES[v])
                                     for w,v in zip(d["window_id"],p,strict=True))
            for field in (["sit_recall"] if source.startswith("xrf") else ["macro_f1","sit_recall","false_sit"]):
                overview.append(dict(domain=name,arm=arm,measure=field,**summary(records,field)))
    for k in ("clean","tracked","pose_tail_16","tracked_pose_tail_16"):
        v=pred["xrf_tracked"]["pose_tail_16"] if k=="tracked_pose_tail_16" else pred["xrf"][k]
        for a,b in [("F0","F1"),("F0","F2"),("F0","F3"),("F1","F3"),("F2","F3")]:
            if a not in cfg["arms"] or b not in cfg["arms"]:
                continue
            changes.append(dict(scenario=k,baseline=a,arm=b,**paired(v[a],v[b],d["group"])))
    files={}
    for name,items in [("conditions",all_rows),("epoch10",fixed),("paired",changes),("xrf_predictions",by_window),
                       ("overview",[{**r,"tracked":r.get("tracked","")} for r in overview])]:
        f=out/(name+".csv")
        write_rows(f,items)
        files[f.name]=checksum(f)
    write_json(out/"verification.json",dict(status="PASS",engine=REV,test_used=False,
               seed=cfg["seed"],archive_checks=verified,training=log,files=files,
               inference=checksum(out/"inference_receipt.json"),script=checksum(Path(__file__))))
    print("PASS",out,flush=True)


if __name__=="__main__":
    report(Path(sys.argv[1]).resolve())
