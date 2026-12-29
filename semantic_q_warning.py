"""Floor-to-floor warning of observed RTMO dropout. Only past/current observations are features."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import cv2
import numpy as np
from semantic_q_radar import auc,t
from diagnose_semantic_walk import rows
from ost_semantic_windows.model import overlap
from rise_features import fit,score

IMAGE = ("gray","contrast","sharp","dark")
BOX = ("log_height","aspect","edge","crowd","scale_change","jump")
POSE = ("valid","conf","ankles","knees","crop","delta_valid","delta_conf","recent_min")
MODELS = {"image":IMAGE,"box":BOX,"image_box":IMAGE+BOX,"pose":POSE,"combined":IMAGE+BOX+POSE}


def observe(im,p,others):
    x,y,u,v = p["box"]
    h,w = v-y,u-x
    roi = im[max(0,int(y)):min(360,int(np.ceil(v))),max(0,int(x)):min(640,int(np.ceil(u)))]
    if not roi.size:
        raise ValueError("Bad ROI")
    sc = np.where(p["mask"],p["scores"],0.)
    return dict(log_height=np.log(h),height=h,aspect=w/h,
        edge=int(min(x,y,640-u,360-v)<=2),crowd=overlap(np.array(p["box"]),others),
        gray=roi.mean()/255,contrast=roi.std()/255,dark=(roi<40).mean(),
        sharp=np.log1p(cv2.Laplacian(roi,cv2.CV_32F).var()),cx=(x+u)/2,cy=(y+v)/2,
        valid=int(p["valid_joints"]),conf=sc.mean(),ankles=sc[15:].mean(),knees=sc[13:15].mean(),
        crop=int(p["source"]=="crop"),dual=int(all(p["mask"][15:17])))


def data(sc):
    f = sc["files"]
    path = t.checked(f["pose"]["path"],f["pose"]["sha"])
    sha = t.read(path.parent/"summary.json")["sha256"]
    t.require(sha[path.name]==f["pose"]["sha"],"Mismatched pose")
    audit = iter(rows(t.checked(path.parent/"frame_audit.csv",sha["frame_audit.csv"])))
    index = rows(t.checked(f["index"]["path"],f["index"]["sha"]))
    result = defaultdict(list)
    with path.open(encoding="utf8") as fp,t.checked(f["archive"]["path"],f["archive"]["sha"]).open("rb") as src:
        for j,line in enumerate(fp):
            fr = json.loads(line)
            people = fr["tracks"]
            if not people:
                continue
            r = index[j]
            t.require(fr["frame"]==j==int(r["frame"]) and fr["rgb_ns"]==int(r["rgb_ns"])
                      and fr["arrival_ns"]==int(r["arrival_ns"]),"Frame alignment")
            src.seek(int(r["offset"]))
            im = cv2.imdecode(np.frombuffer(src.read(int(r["size"])),np.uint8),cv2.IMREAD_GRAYSCALE)
            t.require(im.shape==(360,640),"JPEG")
            for p in people:
                a = next(audit)
                tid = p["track_id"]
                t.require(int(a["track_id"])==tid and int(a["frame"])==j and
                          int(a["C"])==p["valid_joints"]==sum(p["mask"]),"Wrong pose")
                row = observe(im,p,[q["box"] for q in people if q is not p])
                reason = ("full_ok" if int(a["A"])>=6 else "crop_ok" if row["valid"]>=6 else
                          "screened" if int(a["B"])>=6 else a["crop_status"])
                result[tid].append(dict(scene=sc["code"],track=tid,frame=j,stamp=fr["rgb_ns"],
                                        arrival=fr["arrival_ns"],reason=reason,**row))
    t.require(next(audit,None) is None and sum(map(len,result.values()))==sc["rows"],"Missing rows")
    return result


def contiguous(a,b):
    return (b["frame"]==a["frame"]+1 and 0<b["stamp"]-a["stamp"]<=110_000_000
            and 0<b["arrival"]-a["arrival"])


def prefix(seq,i):
    # Track times and IDs never become classifier inputs.
    r = seq[i]
    prev = seq[i-1] if i and contiguous(seq[i-1],r) else r
    past = [r["valid"]]
    for j in range(i,max(0,i-3),-1):
        if not contiguous(seq[j-1],seq[j]):
            break
        past.append(seq[j-1]["valid"])
    return dict(r,scale_change=abs(r["log_height"]-prev["log_height"]),
                jump=np.hypot(r["cx"]-prev["cx"],r["cy"]-prev["cy"])/r["height"],
                delta_valid=r["valid"]-prev["valid"],delta_conf=r["conf"]-prev["conf"],recent_min=min(past))


def samples(seqs,target,horizon):
    def good(r):
        return r["valid"]>=6 if target=="skeleton" else r["dual"]==1
    for seq in seqs:
        for i in range(len(seq)-horizon):
            if not good(seq[i]):
                continue
            x = prefix(seq,i)
            # Labels and lead are computed after extracting the prefix.
            if not all(contiguous(seq[k],seq[k+1]) for k in range(i,i+horizon)):
                continue
            onset = next((seq[k] for k in range(i+1,i+horizon+1) if not good(seq[k])),None)
            yield dict(x,fail=int(onset is not None),onset=onset["frame"] if onset else -1,
                       lead_ms=(onset["stamp"]-seq[i]["stamp"])/1e6 if onset else 0.,
                       arrival_lead_ms=(onset["arrival"]-seq[i]["arrival"])/1e6 if onset else 0.)


def rate(n,d):
    return n/d if d else None


def metrics(rows,values,threshold):
    y = np.array([r["fail"] for r in rows],bool)
    alarm = values>threshold
    hit = y&alarm
    correct = int(hit.sum())
    events = defaultdict(list)
    for r,flag in zip(rows,alarm):
        if r["fail"]:
            key = (r["scene"],r["track"],r["onset"])
            events[key].append((flag,r["lead_ms"],r["arrival_lead_ms"]))
    leads = [max((l,a) for f,l,a in seq if f) for seq in events.values() if any(f for f,_,_ in seq)]
    # Average precision at distinct score thresholds (ties handled as a block).
    order = np.argsort(-values)
    end = np.r_[np.diff(values[order])!=0,True]
    tp = np.cumsum(y[order])[end]
    precision = tp/np.arange(1,len(y)+1)[end]
    ap = np.diff(np.r_[0,tp])@precision/max(1,y.sum())
    return dict(n=len(y),positive=int(y.sum()),prevalence=y.mean(),auc=auc(y,values),ap=ap,
                alarms=int(alarm.sum()),tp=correct,precision=rate(correct,int(alarm.sum())),
                recall=rate(correct,int(y.sum())),fpr=rate(int((alarm&~y).sum()),int((~y).sum())),
                events=len(events),warned=len(leads),event_recall=rate(len(leads),len(events)),
                ahead100=sum(l>=100 for l,a in leads),ahead180=sum(l>=180 for l,a in leads),
                lead_ms=np.median([v[0] for v in leads]) if leads else None,
                arrival_ms=np.median([v[1] for v in leads]) if leads else None,
                threshold=threshold)


def train(rows,cols):
    x = np.array([[r[k] for k in cols] for r in rows])
    y = np.array([r["fail"] for r in rows])
    # Equal total class mass, equal row weights within each class.
    model = fit(x,y,np.column_stack([y,np.zeros_like(y)]))
    thresholds = np.quantile(score(x[y==0],model),[.90,.99],method="higher")
    return model,tuple(map(float,thresholds))


def run(out,scenes):
    groups = {sc["code"]:list(data(sc).values()) for sc in scenes[1:]}
    all_rows = [r for seqs in groups.values() for seq in seqs for r in seq]
    t.require(len(all_rows)==8704,"Cohort drift")
    t.write_rows(out/"frames.csv",all_rows)
    reasons,risks,summary,preds,models = [],[],[],[],{}
    for scene,seqs in groups.items():
        obs = [r for seq in seqs for r in seq]
        for reason,n in sorted(Counter(r["reason"] for r in obs).items()):
            reasons.append(dict(scene=scene,reason=reason,n=n))
        for label,func in [("height_lt64",lambda r:r["height"]<64),
                           ("edge",lambda r:r["edge"]),("crowd",lambda r:r["crowd"]>.35),
                           ("dark_roi",lambda r:r["gray"]<.25),("low_contrast",lambda r:r["contrast"]<.12)]:
            for value in (0,1):
                sel = [r for r in obs if bool(func(r))==value]
                missed = sum(r["valid"]<6 for r in sel)
                risks.append(dict(scene=scene,feature=label,value=value,n=len(sel),missed=missed,
                                  fraction=rate(missed,len(sel))))
    for target in ("skeleton","ankles"):
        for h in (1,3):
            pack = {s:list(samples(seqs,target,h)) for s,seqs in groups.items()}
            for hold,tr in (("F4","F8"),("F8","F4")):
                val = pack[hold]
                for name,keys in MODELS.items():
                    head,(thr,strict) = train(pack[tr],keys)
                    models[f"{target}_{h}_{hold}_{name}"] = dict(train=tr,keys=keys,head=head,threshold=thr,strict=strict)
                    v = score(np.array([[r[k] for k in keys] for r in val]),head)
                    summary.append(dict(target=target,horizon=h,held=hold,model=name,**metrics(val,v,thr)))
                    if name in ("combined","pose"):
                        summary.append(dict(target=target,horizon=h,held=hold,model=name+"_strict",
                                            **metrics(val,v,strict)))
                        for r,s in zip(val,v):
                            preds.append(dict(target=target,model=name,horizon=h,held=hold,track=r["track"],frame=r["frame"],
                                fail=r["fail"],onset=r["onset"],lead_ms=r["lead_ms"],margin=s,
                                warning=int(s>thr),strict=int(s>strict)))
    for key,records in dict(reasons=reasons,risks=risks,warning=summary,alerts=preds).items():
        t.write_rows(out/(key+".csv"),records)
    t.write_json(out/"warning_heads.json",models)
