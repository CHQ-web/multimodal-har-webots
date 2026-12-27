"""Open-ScientistTwo standing audit on the two reviewed Semantic2D floors."""
import sys
import json
import hashlib
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
import torch
from diagnose_semantic_walk import RUN, LOCK, get, rows, raw_data, REFERENCE, SHA, PARENT, BASE, REVIEW, t
from semantic_p4 import weights, predictor, sequences
from semantic_three_report import measure
from standing_replay import routing, classify
from standing_evidence import ARMS, changes, describe, pair_flow, contact
from walk_review import page


def inputs():
    proof,d = get(RUN,LOCK)
    ref,a = get(REFERENCE,SHA)
    parent,p = get(PARENT,ref["parent"])
    t.require(proof["parent"]==SHA and proof["seeds"]==ref["seeds"]==parent["seeds"],"Unpaired")
    model = t.read(t.checked(REFERENCE/"model.json",ref["files"]["model.json"]))
    z, manifest = raw_data(d,parent)
    idx = np.flatnonzero(d["split"]=="floor_reviewed")
    ordered = [list(p["window_id"]).index(w) for w in d["window_id"][idx]]
    for k in ("window_id","scene","y","track_id","split"):
        np.testing.assert_array_equal(d[k][idx],a[k][idx])
        np.testing.assert_array_equal(d[k][idx],p[k][ordered])
    z = {k:v[idx] for k,v in z.items()}
    z.update(scene=d["scene"][idx],split=d["split"][idx])
    with np.load(REVIEW/"floor_reviewed.npz") as floor:
        np.testing.assert_array_equal(z["window_id"],floor["window_id"])
        z["grid_ns"] = floor["grid_ns"]
    m = d["pred"][proof["arms"].index("M10")][:,idx]
    np.testing.assert_array_equal(m,a["pred"][ref["arms"].index("M10")][:,idx])
    errors = (m==0)&(z["y"]==1)
    cases = errors.any(0)
    accepted = p["accepted"][ordered]
    t.require(len(idx)==121 and cases.sum()==6 and errors.sum()==22 and accepted[cases].all(), "Cohort changed")
    prior = dict(p4=a["pred"][0][:,idx], m=m, post=a["post"][idx], cam=a["cam"][idx],
                 radar=a["radar"][idx]*a["gate"][idx], present=a["present"][idx],
                 seeds=proof["seeds"], odom=parent["odom"])
    return z,manifest,accepted,cases,prior,model


def detections(archive):
    folder = archive.parent.parent/"semantic2d_visual_v1"
    proof = t.read(folder/"verification.json")
    t.require(proof["status"]=="PASS" and proof["engine"]==t.REV,"Unverified detections")
    audit = t.read(t.checked(folder/"audit.json",proof["score"]["audit_sha256"]))
    data = defaultdict(list)
    for r in rows(t.checked(folder/"detections.csv",audit["source_products"]["detections.csv"])):
        data[int(r["frame"])].append([float(r[k]) for k in ("x1","y1","x2","y2","confidence")])
    return data


def evidence(out,z,manifest,accepted,cases,prior):
    src = t.read(BASE/"verification.json")
    cfg = t.read(t.checked(BASE/"snapshot/config.json",src["snapshot"]["config.json"]))
    measures, details, cards = [], [], []
    variants = {k:(z["X"].copy(),z["boxes"].copy()) for k in ARMS}
    for sc in cfg["scenes"][1:]:
        code,files = sc["code"],sc["files"]
        archive = Path(files["archive"]["path"])
        det = detections(archive)
        group = np.flatnonzero(z["scene"]==code)
        needed = set(z["frame"][group].flatten())
        index = rows(t.checked(files["index"]["path"],files["index"]["sha"]))
        with t.checked(files["pose"]["path"],files["pose"]["sha"]).open(encoding="utf8") as fp:
            frames = {j:json.loads(line) for j,line in enumerate(fp) if j in needed}
        od = dict(np.load(t.checked(Path(files["sensors"]["path"]).with_name("odom.npz"),prior["odom"][code])))
        with archive.open("rb") as fp:
            for seq in sequences(z):
                if z["scene"][seq[0]]!=code:
                    continue
                prev = None
                shift = np.zeros(2)
                for i in seq:
                    key,tid = str(z["window_id"][i]),int(z["track_id"][i])
                    ids,take,inv = np.unique(z["frame"][i],return_index=True,return_inverse=True)
                    inv = inv.reshape(-1)
                    x,box,times = [z[k][i,take] for k in ("X","boxes","rgb_ns")]
                    people,conf,flow,support,images,targets = [],[],[],[],[],[]
                    for j,(f,s) in enumerate(zip(ids,take)):
                        fr,r = frames[f],index[f]
                        t.require(fr["frame"]==int(r["frame"])==f and
                                  fr["rgb_ns"]==times[j]==int(r["rgb_ns"]),"Clock")
                        fp.seek(int(r["offset"]))
                        payload = fp.read(int(r["size"]))
                        t.require(hashlib.sha256(payload).hexdigest()==z["hash"][i,s],"Image")
                        im = cv2.imdecode(np.frombuffer(payload,np.uint8),1)
                        gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                        pp = fr["tracks"]
                        target, = [p for p in pp if p["track_id"]==tid]
                        np.testing.assert_array_equal(np.float32(target["box"]),box[j])
                        matches = [d for d in det[f] if np.array_equal(np.float32(d[:4]),box[j])]
                        t.require(len(matches)==1,"Cannot tie tracked box to unique RF-DETR row")
                        conf.append(matches[0][4])
                        n = 0
                        if prev is not None and 0 < times[j]-prev[0] <= 100_000_000:
                            vec,n = pair_flow(prev[1],gray,prev[2],pp,prev[3])
                            shift = shift+vec
                        prev = (times[j],gray,pp, np.array([(box[j,0]+box[j,2])/2,box[j,3]]))
                        support.append(n)
                        flow.append(shift.copy())
                        people.append(pp)
                        targets.append(target)
                        images.append(im)
                    flow,support = np.asarray(flow),np.asarray(support)
                    for arm in ARMS[1:]:
                        aa,bb = changes(arm,x,box,times,flow)
                        variants[arm][0][i],variants[arm][1][i] = aa[inv],bb[inv]
                    if z["y"][i]!=1:
                        continue
                    cohort = "case" if cases[i] else "control" if (prior["m"][:,i]==1).all() else "other"
                    name = f"{code}_{tid}_{ids[0]}"
                    stats,err,be,sway = describe(x,box,times,ids,tid,people,od,flow,support,conf)
                    measures.append(dict(case=name,group=cohort,window=key,first=ids[0],last=ids[-1],
                        frames=len(ids),accepted_steps=accepted[i].sum(),identity=manifest[key]["identity"],
                        lidar_used=int(prior["present"][i]),errors=int((prior["m"][:,i]==0).sum()),**stats))
                    if not cases[i]:
                        continue
                    t.require(manifest[key]["action"]=="Standing" and len(ids)==int(manifest[key]["native_observations"]),
                              "Unexpected label or skipped frame")
                    cards.append(contact(out,name,ids,images,box,people,tid))
                    for j,f in enumerate(ids):
                        p = targets[j]
                        details.append(dict(case=name,frame=f,rgb_ns=times[j],confidence=conf[j],
                            x1=box[j,0],y1=box[j,1],x2=box[j,2],y2=box[j,3],source=p["source"],
                            knees=sum(p["mask"][13:15]),ankles=sum(p["mask"][15:17]),valid=p["valid_joints"],
                            bg_x=flow[j,0]-flow[0,0],bg_y=flow[j,1]-flow[0,1],features=support[j],
                            jitter_pct=err[j] if np.isfinite(err[j]) else "",
                            sway_pct=sway[j]*100 if all(p["mask"][k] for k in (5,6,11,12)) else "",
                            box_jitter_pct=be[j] if np.isfinite(be[j]) else ""))
    t.require(len(cards)==6 and len(details)==114 and len(measures)==77,"Incomplete")
    t.write_rows(out/"standing.csv",measures)
    t.write_rows(out/"frames.csv",details)
    page(out,cards)
    path = out/"index.html"
    text = path.read_text(encoding="utf8").replace("行走窗口复核","站立窗口复核").replace("10 个行走","6 个站立")
    start,end = text.index("青框表示"),text.index("</p>")
    path.write_text(text[:start]+"青框为已核对的 RF-DETR 框，绿线为有效腿部骨架。画面保留原始视野，关闭标记可检查脚部和沙发遮挡。"+text[end:],encoding="utf8")
    return variants


@torch.no_grad()
def worker(out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    z,manifest,accepted,cases,prior,model = inputs()
    routes = list(routing(z,accepted))
    variants = evidence(out,z,manifest,accepted,cases,prior)
    models,*heads = weights()
    t.require([c["training_seed"] for c in models]==prior["seeds"],"Seeds")
    predictors = [predictor(c) for c in models]
    old,y = prior["m"],z["y"]
    summary,detail,seed_rows,preds = [],[],[],[]
    for arm,(x,box) in variants.items():
        np.testing.assert_array_equal(x[...,2:],z["X"][...,2:])
        radar = prior["radar"] if arm!="camera_no_laser" else np.zeros_like(prior["radar"])
        p4,post,cam,p = classify(dict(z,X=x,boxes=box),accepted,routes,predictors,heads,model,radar)
        np.testing.assert_array_equal(p<0,old<0)
        if arm=="M10":
            np.testing.assert_array_equal(p4,prior["p4"])
            np.testing.assert_array_equal(p,old)
            np.testing.assert_allclose(post,prior["post"],atol=1e-6)
            np.testing.assert_allclose(cam,prior["cam"],atol=1e-6)
        preds.append(p)
        err = (old==0)&(y==1)
        records = []
        for j,seed in enumerate(prior["seeds"]):
            m,_ = measure(y,p[j],old[j])
            row = {k:m[k] for k in ("stand_walk","stand_sit","stand_recall","walk_recall","sit_recall","macro_f1")}
            records.append(row)
            seed_rows.append(dict(arm=arm,seed=seed,**row))
        summary.append(dict(arm=arm,recovered=int((err&(p==1)).sum()),
            shifted_to_sit=int((err&(p==2)).sum()),stay_walk=int((err&(p==0)).sum()),
            new_walk=int(((old!=0)&(p==0)&(y==1)).sum()),
            lost_stand=int(((old==1)&(p!=1)&(y==1)).sum()),
            lost_walk=int(((old==0)&(p!=0)&(y==0)).sum()),
            lost_sit=int(((old==2)&(p!=2)&(y==2)).sum()),
            **{k:np.mean([r[k] for r in records]) for k in records[0]}))
        for i in np.flatnonzero(cases):
            detail.append(dict(window=z["window_id"][i],arm=arm,post=post[i],cam=cam[i],
                gated_lidar=radar[i],p4="".join(map(str,p4[:,i])),
                m10="".join(map(str,p[:,i])),fixed=int((err[:,i]&(p[:,i]==1)).sum())))
    t.write_rows(out/"summary.csv",summary)
    t.write_rows(out/"by_window.csv",detail)
    t.write_rows(out/"per_seed.csv",seed_rows)
    np.savez_compressed(out/"predictions.npz",arms=ARMS,pred=preds,window=z["window_id"],y=y,cases=cases)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,parent=LOCK,
        seeds=prior["seeds"], arms=ARMS,labels_changed=False,frames=114,matched=int(old.size),
        code={f:t.checksum(t.HERE/f) for f in ("diagnose_semantic_standing.py","standing_evidence.py",
            "standing_replay.py","walk_diagnostic.py","walk_review.py","semantic_p4.py","semantic_three_way.py")},
        files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    if len(sys.argv)>1:
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = t.RESULTS/"standing_diagnostic"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=1800)
        t.require((out/"verification.json").exists(),"No receipt")
        print("PASS",out)
