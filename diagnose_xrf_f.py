"""Matched XRF55 box-source and input-sensitivity study with Open-ScientistTwo."""
from datetime import datetime
from pathlib import Path
import shutil
import numpy as np
from evaluate_xrf_sitting import (RESULTS,BASE,HERE,OST,REV,CLASSES,engine,checked,read,require,checksum,
                                  write_json,table,cohort,SOURCE,SOURCE_SHA)
from ost_semantic_windows.model import features,motion
from report_xrf_sitting import rates

CACHE=BASE/"processed/xrf_f_diagnosis_v1"
PRIOR=RESULTS/"xrf_sitting_afij/run_20261221_135225_315820"
EF=RESULTS/"fusion_ef_v2/20261218_144214_988807"
AB=RESULTS/"fusion_training_v2/20261218_140812_579127"
CD=RESULTS/"fusion_training_v2/20261218_141739_670634"


def tracking(d):
    manifest=read(CACHE/"manifest.json")
    require(manifest["sha"]==SOURCE_SHA and manifest["code"]==checksum(HERE/"xrf_f_boxes.py"),"Box cache")
    u=[];b=[];warm=0
    for i,key in enumerate(d["window_id"]):
        name=key.split("-")[1]+".npz"
        with np.load(checked(CACHE/name,manifest["files"][name])) as a:
            boxes,ids,seq=a["boxes"],a["ids"],a["frame"]
        require(np.array_equal(seq,d["frame"][i]),"Wrong frame")
        if ids[0]<0 and seq[0]==seq[1] and ids[1]>=0:
            # Both ticks show exactly the same source image. Offline confirmation only.
            boxes[0]=boxes[1]
            ids[0]=ids[1]
            warm+=1
        require(np.isfinite(boxes).all() and ids.min()>=0 and len(set(ids))==1,"Track check "+key)
        u.append(features(boxes*.5,d["native_xy"][i]*.5,d["confidence"][i],d["X"][i,:,:,3]>.5))
        b.append(motion(boxes*.5))
    return np.stack(u),np.stack(b),warm


def linear_probe(d,raw):
    # Offline diagnostic only. Preserve the observed joint flags and probabilities.
    x=d["X"].copy()
    boxes=d["boxes"].copy()
    for i,t in enumerate(raw["source_ms"]):
        grid=d["grid_ms"][i]
        k=np.searchsorted(t,grid,side="right")-1
        require(np.array_equal(raw["frame"][i,k],d["frame"][i]),"Native grid")
        f=((grid-t[k])/(t[k+1]-t[k])).astype(np.float32)[:,None]
        z=raw["X"][i]
        visible=(z[k,:,3]*z[k+1,:,3])[:,:,None]
        x[i,:,:,:2]+=f[:,:,None]*visible*(z[k+1,:,:2]-z[k,:,:2])
        r=raw["boxes"][i]
        boxes[i]+=f*(r[k+1]-r[k])
    return x,np.stack([motion(p) for p in boxes])


def describe(scope,x,m):
    labels=["width","height","width_over_height","center_speed","visibility","lower_visibility",
            "hip_knee_drop","ankle_knee_drop","nose_hip_drop"]
    valid=m[:,:,4]>.5
    def avg(z,mask):
        return np.where(mask,z,0).sum(1)/np.maximum(1,mask.sum(1))
    def dist(k,l):
        mask=(x[:,:,k,3]*x[:,:,l,3])>.5
        values=avg(np.abs(x[:,:,k,1]-x[:,:,l,1]),mask)
        return np.where(mask.any(1),values,np.nan)
    w,h=[avg(m[:,:,k],valid) for k in (2,3)]
    measures=(w,h,w/h,avg(np.linalg.norm(m[:,:,:2],axis=2),valid),x[:,:,:,3].mean((1,2)),
              x[:,:,11:,3].mean((1,2)),dist(11,13),dist(15,13),dist(0,11))
    rows=[]
    for name,values in zip(labels,measures,strict=True):
        values=values[np.isfinite(values)]
        if not len(values):continue
        p=np.percentile(values,[10,50,90])
        rows.append(dict(scope=scope,feature=name,n=len(values),p10=p[0],median=p[1],p90=p[2]))
    return rows


def prepare(dst,d):
    proof=read(PRIOR/"verification.json")
    require(proof["status"]=="PASS" and proof["engine"]==REV and not proof["test_used"],"Prior")
    plan=read(checked(PRIOR/"plan.json",proof["sha"]["plan.json"]))
    prev=read(checked(PRIOR/"pass1.json",proof["sha"]["pass1.json"]))["outputs"]
    old=PRIOR/"snapshot"
    for name in ["reference_loader.py","masked_gcn_tcn.py","baseline_model.py","data.py"]:
        shutil.copyfile(checked(old/name,plan["snapshot"][name]),dst/name)
    shutil.copyfile(HERE/"ost_xrf_f/eval.py",dst/"eval.py")
    models={}
    for arm,root,key in [("A",AB,"reference"),("C",CD,"reference"),("E",EF,"E"),("F",EF,"F")]:
        receipt=read(root/"receipt.json")
        cfg=read(checked(root/"config.json",receipt["config.json"]))
        metrics=read(checked(root/key/"metrics.json",receipt[str(Path(key)/"metrics.json")]))
        require(not cfg["test_used"] and cfg["seed"]==2026 and metrics["model"]=="reference","Model")
        require(all(cfg["code"][f]==plan["snapshot"][f] for f in ("baseline_model.py","masked_gcn_tcn.py")),"Base")
        # Frozen loader selects the reference architecture through its "A" alias.
        models[arm]=dict(group="A",arm=arm,device="cpu",epoch=metrics["best_epoch"],windows=cfg["windows_sha256"],
            weights=str(checked(root/key/"best.pth",metrics["checkpoint_sha256"])),weight_sha=metrics["checkpoint_sha256"])
    folder=Path(cfg["data"])
    require(len({c["windows"] for c in models.values()})==1,"Training mismatch")
    meta=read(checked(folder/"windows.json",cfg["windows_sha256"]))
    require(meta["classes"]==list(CLASSES) and not meta["test_used"],"Class order")
    distributions=[]
    for split in ("train","validation"):
        with np.load(checked(folder/(split+".npz"),meta["splits"][split]["sha256"])) as z:
            xx,mm,y,domain=[z[k] for k in ("X","motion","y","domain")]
        if split=="train":
            for source in ("SAFER","UP-Fall"):
                for cls in (1,2):
                    mask=(domain==source)&(y==cls)
                    distributions+=describe(source+"_"+CLASSES[cls],xx[mask],mm[mask])
    x,m=d["X"],d["motion"]
    u,b,warm=tracking(d)
    distributions+=describe("XRF55",x,m)+describe("XRF55_tracked",u,b)
    for cls in (1,2):
        mask=np.array(prev["F_2026"]["pred"])==cls
        distributions+=describe("XRF55_pred_"+CLASSES[cls],x[mask],m[mask])
    table(dst.parent/"distribution.csv",distributions,list(distributions[0]))
    raw=read(SOURCE/"summary.json")["hashes"]["sitting_native15.npz"]
    with np.load(checked(SOURCE/"sitting_native15.npz",raw)) as a:
        native=dict(a)
    require(np.array_equal(native["window_id"],d["window_id"]),"Native order")
    linear,lm=linear_probe(d,native)
    path=dst.parent/"features.npz"
    np.savez(path,x=x,m=m,u=u,b=b,linear=linear,lm=lm,slow=native["X"],sm=native["motion"],val=xx,vm=mm)
    config=dict(input=str(path),sha=checksum(path),classes=list(CLASSES),models=models,same_frame_init=warm)
    write_json(dst/"config.json",config)
    write_json(dst/"task_spec.json",dict(title="F input diagnostics",primary_metric="windows",eval_timeout=360))
    return config,prev,y


def run():
    audits=engine(OST.resolve())
    d=cohort()
    dst=RESULTS/"xrf_f_diagnosis"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")/"snapshot"
    dst.mkdir(parents=True)
    out=dst.parent
    print(out,flush=True)
    audit=read(CACHE/"training_audit.json")
    require(audit["matched_epochs"]==25 and audit["script"]==checksum(HERE/"audit_xrf_f_training.py"),"F replay")
    shutil.copyfile(checked(CACHE/"mask_replay.csv",audit["replay_sha"]),out/"mask_replay.csv")
    write_json(out/"training_audit.json",audit)
    cfg,prev,y=prepare(dst,d)
    lock=audits.hashes(dst)
    def hashes():
        return {p.name:checksum(p) for p in dst.iterdir() if p.is_file()}
    snapshot=hashes()
    for pass_id in (1,2):
        print("OST full validation",pass_id,flush=True)
        r=audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        checked(cfg["input"],cfg["sha"])
        require(r["feature_sha"]==cfg["sha"] and hashes()==snapshot,"Changed input")
        for c in cfg["models"].values():
            checked(c["weights"],c["weight_sha"])
        write_json(out/f"pass{pass_id}.json",r)
        cases=r["conditions"]
        for arm,k in (("A","GCN_TCN_2026"),("F","F_2026")):
            require(cases["original"][arm]==prev[k]["pred"],"Previous external predictions")
            root=AB/"reference" if arm=="A" else EF/"F"
            cm=np.bincount(y*3+np.array(cases["validation_original"][arm]),minlength=9).reshape(3,3)
            require(cm.tolist()==read(root/"metrics.json")["validation"]["confusion_matrix"],"Validation changed")
        if pass_id==1:
            for k,g in cases.items():
                if not k.startswith("validation"):print(k,[v.count(2) for v in g.values()],flush=True)
    require(read(out/"pass1.json")==r,"Replay mismatch")
    rows=[]; controls=[]; predictions=[]
    for k,g in cases.items():
        for arm,p in g.items():
            z=np.asarray(p)
            if k.startswith("validation"):
                for cls in range(3):
                    controls.append(dict(condition=k,arm=arm,truth=CLASSES[cls],**rates(z[y==cls])))
                continue
            orig=np.asarray(cases["original"][arm])
            rows.append(dict(condition=k,arm=arm,**rates(z),fixed=int(((orig!=2)&(z==2)).sum()),
                             lost=int(((orig==2)&(z!=2)).sum())))
            predictions.extend(dict(window=w,condition=k,arm=arm,prediction=CLASSES[v])
                               for w,v in zip(d["window_id"],p,strict=True))
    for name,items in [("sensitivity",rows),("validation",controls),("predictions",predictions)]:
        table(out/(name+".csv"),items,list(items[0]))
    write_json(out/"verification.json",dict(status="PASS",engine=REV,passes=2,training=False,test_used=False,
        original_A_F_match=True,validation_A_F_match=True,conditions=len(cases),snapshot=snapshot,
        same_frame_init=cfg["same_frame_init"],script=checksum(Path(__file__)),
        files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("PASS",out)

if __name__=="__main__":
    run()
