"""Measure raw paired-surface support and test binary separation on development splits."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from semantic_p4 import sources, dataset, BASE, REVIEW, t
from evaluate_semantic_three import PARENT
from evaluate_semantic_walk import SHA, REFERENCE
from ost_semantic2d.model import Geometry
from rise_features import fit,score
from semantic_q_features import legs,summarize

ARMS = ("Q0","Q1","midpoint","spacing","Q2","occupancy","Q3")


def plans():
    doc = t.read(BASE/"verification.json")
    cfg = t.read(t.checked(BASE/"snapshot/config.json",doc["snapshot"]["config.json"]))
    root = Path(cfg["scenes"][0]["files"]["decisions"]["path"]).parents[1]
    co = t.read(t.checked(root/"snapshot/config.json",t.read(root/"verification.json")["snapshot"]["config.json"]))
    b = co["files"]["model"]
    geo = Geometry(t.read(t.checked(b["path"],b["sha"])))
    for sc in cfg["scenes"][1:]:
        c = t.read(t.RESULTS/"semantic2d_floors_v1"/sc["name"]/"floor_validation.json")["spatial"]
        t.require(c["lobby_sha256"]==b["sha"] and c["shift_px"]==co["shift"],"Calibration")
    return cfg["scenes"],geo,co["shift"]


def observations(d,i,frames,bg,geo,dy,accepted):
    anchor,paired,single,records = [],[],[],[]
    used = set()
    _,idx = np.unique(d["frame"][i],return_index=True)
    for s in idx:
        f = int(d["frame"][i,s])
        fr = frames[f]
        j = int(d["scan"][i,s])
        tid = d["track_id"][i]
        t.require(fr["frame"]==f and fr["rgb_ns"]==d["rgb_ns"][i,s] and fr["scan_index"]==j,"Clock")
        if j<0 or j in used or not bg.ok[j] or not accepted[i,s]:
            continue
        used.add(j)
        ts = int(bg.st[j])
        t.require(bg.sa[j]<=fr["arrival_ns"] and 18_750_000<=fr["rgb_ns"]-ts<=50_000_000,"Scan age")
        pp = fr["tracks"]
        p, = [v for v in pp if v["track_id"]==tid]
        np.testing.assert_array_equal(np.float32(p["box"]),d["boxes"][i,s])
        if d["lidar_mask"][i,s,0]:
            b = int(d["beam"][i,s,0])
            t.require(b>=0 and bg.valid[j,b],"L8 beam")
            pt = bg.xy(j,np.array([b]))[0]
            np.testing.assert_allclose(pt,d["lidar"][i,s,0,1:3],atol=1e-5)
            anchor.append((ts,pt,bg.rot[j]@pt+bg.offset[j]))
        c = geo.clusters(bg.raw[j],bg.valid[j])
        widths = np.linalg.norm(bg.xy(j,c[:,0].astype(int))-bg.xy(j,c[:,1].astype(int)),axis=1)
        matches = legs(pp,c,widths,dy)[tid]
        centers, clouds, beams = [],[],[]
        for k,a in sorted(matches.items()):
            lo,hi,mid = map(int,c[a,:3])
            points = bg.xy(j,np.arange(lo,hi+1))
            clouds.append(points@bg.rot[j].T+bg.offset[j])
            centers.append(bg.rot[j]@c[a,4:6]+bg.offset[j])
            beams.append(mid)
        sep = np.linalg.norm(centers[0]-centers[1]) if len(centers)==2 else np.nan
        pair = bool(.10<=sep<=.85)
        if pair:
            paired.append((ts,np.stack(centers)))
        if clouds:
            single.append((ts,np.concatenate(clouds)))
        records.append(dict(window=d["window_id"][i],scene=d["scene"][i],frame=f,scan=j,
                            both_visible=int(all(p["mask"][13:17])),surfaces=len(beams),pair=int(pair),
                            beam1=beams[0] if beams else -1,beam2=beams[1] if len(beams)==2 else -1,
                            separation_m=sep if pair else ""))
    x,mhi,dropped = summarize(anchor,paired,single,d["rgb_ns"][i,-1])
    stats = dict(scans=len(records),anchor=len(anchor),visible=sum(r["both_visible"] for r in records),
                 paired=len(paired),single=len(single),cells=int((mhi>0).sum()),clipped=dropped,
                 pair_span=(paired[-1][0]-paired[0][0])/1e9 if paired else 0.,
                 history_span=(single[-1][0]-single[0][0])/1e9 if single else 0.)
    return x,mhi,stats,records


def auc(y,s):
    pos = np.asarray(y,bool)
    n = pos.sum()
    return float((rankdata(s)[pos].sum()-n*(n+1)/2)/(n*(len(y)-n))) if 0<n<len(y) else None


def metrics(y,v,subset):
    ok = np.isfinite(v)&subset
    pred = v>0
    def rate(a,b):
        return int(a.sum())/int(b.sum()) if b.any() else None
    a,b = ok&(y==0),ok&(y==1)
    rw,rs = rate(a&~pred,a),rate(b&pred,b)
    return dict(total=int(subset.sum()),covered=int(ok.sum()),walk=int(a.sum()),stand=int(b.sum()),
                walk_stand=int((a&pred).sum()),stand_walk=int((b&~pred).sum()),
                walk_recall=rw,stand_recall=rs,ba=(rw+rs)/2 if rw is not None and rs is not None else None,
                auc_stand=auc(y[ok],v[ok]),correct_all=rate(ok&(pred==y),subset))


def evaluate(out,d,xs,stats):
    y = d["y"]
    predictions,heads = {},{}
    rows, coverage = [],[]
    for arm in ARMS:
        ok = np.array([arm in x for x in xs])
        use = ok&(d["split"]=="train")&(y<2)
        v = np.full(len(y),np.nan)
        counts = np.bincount(y[use],minlength=2)
        if min(counts)>=3 and all(len(set(d["track_id"][use&(y==k)]))>=2 for k in (0,1)):
            head = fit(np.stack([x[arm] for x,s in zip(xs,use) if s]),y[use],
                       np.column_stack([y[use],d["track_id"][use]]))
            v[ok] = score(np.stack([x[arm] for x in xs if arm in x]),head)
            heads[arm] = head
        predictions[arm] = v
        for i,s in enumerate(stats):
            s[arm+"_ok"] = int(ok[i])
            s[arm+"_standing_logit"] = float(v[i]) if np.isfinite(v[i]) else ""
    for split in ("train","validation","floor_reviewed","F4","F8"):
        ids = (d["scene"]==split) if split in ("F4","F8") else (d["split"]==split)
        for k in range(3):
            sub = [s for s,sel in zip(stats,ids&(y==k)) if sel]
            coverage.append(dict(split=split,label=k,windows=len(sub),
                **{key:sum(r[key] for r in sub) for key in ("scans","visible","anchor","single","paired",
                                                            "Q1_ok","Q2_ok","Q3_ok")}))
        if split=="train":
            continue
        subset = ids&(y<2)
        def add(group,arm,mask,v):
            rows.append(dict(split=split,subset=group,model=arm,**metrics(y,v,mask)))
        for arm,v in predictions.items():
            add("available",arm,subset,v)
        for arm in ("Q2","Q3"):
            shared = subset&np.isfinite(predictions[arm])&np.isfinite(predictions["Q1"])
            for key in (("Q1","midpoint","spacing","Q2") if arm=="Q2" else ("Q1","occupancy","Q3")):
                add(arm+"_paired",key,shared,predictions[key])
            # One-way fallback: never override an existing Q1 decision.
            add("Q1_first","Q1_then_"+arm,subset,
                np.where(np.isfinite(predictions["Q1"]),predictions["Q1"],predictions[arm]))
    t.write_rows(out/"separation.csv",rows)
    t.write_rows(out/"observability.csv",coverage)
    t.write_json(out/"binary_heads.json",heads)


def audit_beams(out,scenes,records,d):
    # Exact scan reference for QA only, loaded after fitting and prediction.
    lookup = dict(zip(d["window_id"],d["y"]))
    audit = []
    for sc in scenes[1:]:
        base = t.RESULTS/"semantic2d_floors_v1"/sc["name"]/"point_labels"
        rc = t.read(base/"receipt.json")
        t.require(rc["scans_sha256"]==sc["files"]["scans"]["sha"] and rc["classes"][4]=="Person","Label source")
        with np.load(t.checked(base/"reference.npz",rc["sha256"])) as f:
            lab,ref = f["labels"],f["source_index"]
        for k in range(3):
            group = [r for r in records if r["scene"]==sc["code"] and lookup[r["window"]]==k and r["surfaces"]]
            known = [r for r in group if ref[r["scan"]]>=0]
            pair = [r for r in known if r["pair"]]
            mid = [lab[r["scan"],r[name]] for r in known for name in ("beam1","beam2") if r[name]>=0]
            audit.append(dict(scene=sc["code"],label=k,observed=len(group),known_scans=len(known),
                centers=len(mid),person=sum(v==4 for v in mid),furniture=sum(v in (1,6,7) for v in mid),
                pairs=len(pair),both_person=sum(all(lab[r["scan"],r[n]]==4 for n in ("beam1","beam2")) for r in pair)))
    t.write_rows(out/"semantic_audit.csv",audit)


def run(out,scenes,geo,dy):
    ref = t.read(t.checked(REFERENCE/"verification.json",SHA))
    proof = t.read(t.checked(PARENT/"verification.json",ref["parent"]))
    t.checked(REVIEW/"audit.json",proof["audit"])
    t.require(not proof["test_used"] and proof["status"]=="PASS","Development only")
    d = dataset()
    with np.load(t.checked(PARENT/"predictions.npz",proof["files"]["predictions.npz"])) as p:
        for key in ("window_id","split","scene","track_id","y"):
            np.testing.assert_array_equal(d[key],p[key])
        accepted = p["accepted"]
    n = len(d["y"])
    stats,xs,images,records = [None]*n,[None]*n,[None]*n,[]
    for sc,(code,path,bg,sha) in zip(scenes,sources(),strict=True):
        t.require(code==sc["code"] and sha==proof["odom"][code],"Odometry")
        ids = np.flatnonzero(d["scene"]==code)
        wanted = set(d["frame"][ids].flatten())
        with path.open(encoding="utf8") as fp:
            frames = {i:json.loads(line) for i,line in enumerate(fp) if i in wanted}
        for i in ids:
            xs[i],images[i],info,rec = observations(d,i,frames,bg,geo,dy,accepted)
            stats[i] = dict(window=d["window_id"][i],scene=code,track=d["track_id"][i],
                            split=d["split"][i],label=d["y"][i],**info)
            records.extend(rec)
    t.require(n==269 and all(s is not None for s in stats),"Cohort")
    evaluate(out,d,xs,stats)
    t.write_rows(out/"windows.csv",stats)
    np.savez_compressed(out/"features.npz",window=d["window_id"],**{
        name:np.stack([x.get(name,np.full(size,np.nan)) for x in xs])
        for name,size in dict(Q0=4,Q1=4,Q2=7,Q3=5).items()})
    t.write_rows(out/"scans.csv",records)
    np.savez_compressed(out/"mhi.npz",window=d["window_id"],image=images,valid=["Q3" in x for x in xs])
    audit_beams(out,scenes,records,d)
