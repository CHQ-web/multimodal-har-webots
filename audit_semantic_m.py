"""Repeatability, track-level sensitivity and within-scene negative controls."""
from pathlib import Path
import sys
import numpy as np
from evaluate_semantic_m import t,SOURCE,ARMS,metrics,fuse


def verified(p):
    proof=t.read(p/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"] and proof["engine"]==t.REV,"Receipt")
    for k,h in proof["files"].items():
        t.checked(p/k,h)
    return proof


def audit(p,repeat,out):
    a,b=verified(p),verified(repeat)
    t.require(p.resolve()!=repeat.resolve() and a==b,"Different replay")
    d=dict(np.load(p/"predictions.npz"))
    y,scene,split,pred=d["y"],d["scene"],d["split"],d["pred"]
    scores={k:d[k] for k in ("visual","L8","L8w","L11w")}
    t.require(np.array_equal(fuse(pred[0],scores),pred),"Decision mismatch")
    rows=[]
    rng=np.random.default_rng(20261227)
    for subset,name in (("validation","Lobby"),("floor_reviewed","Floors")):
        take=split==subset
        ws=take&(y<2)
        for i,arm in enumerate(ARMS):
            row=pred[i]
            correct=row==y
            ix=take&(y==1)
            tracks=sorted(set(zip(scene[ix],d["track_id"][ix])))
            track_rates=[]
            improved=0
            for s,tid in tracks:
                same=ix&(scene==s)&(d["track_id"]==tid)
                track_rates.append(float(correct[:,same].mean()))
                improved+=int(np.any(correct[:,same] & (pred[0,:,same].T!=1)))
            st_rates=correct[:,ix].mean(1)
            errors=(((y==1)&(row==0))|((y==0)&(row==1)))[:,ws].sum(1)
            source=SOURCE[i]
            diag={}
            if source:
                # Preserve scene, P4 eligibility and availability. No grouping by target label.
                ref=(pred[0,0]>=0)&(d[source+"_gain"]>0)&take
                shuffled=np.tile(scores[source],(1000,1))
                for s in np.unique(scene[take]):
                    ids=np.flatnonzero(ref&(scene==s))
                    shuffled[:,ids]=rng.permuted(shuffled[:,ids],axis=1)
                prior=np.where(pred[0]==1,1.,-1.)
                if i==5:
                    prior+=scores["visual"]
                hit=(prior[None]+shuffled[:,None,:])>0
                eligible=(pred[0]==0)|(pred[0]==1)
                lost=(hit&(y==0)|~hit&(y==1))&eligible&ws
                baseline=lost.sum(2).mean(1)
                diag=dict(shuffle_errors=float(baseline.mean()),shuffle_standing=float(
                    (hit&eligible&ix).sum(2).mean()/ix.sum()),observed_minus_shuffled=float(errors.mean()-baseline.mean()))
            rows.append(dict(subset=name,arm=arm,standing_tracks=len(tracks),improved_tracks=improved,
                track_macro=float(np.mean(track_rates)),min_recall=float(st_rates.min()),
                max_recall=float(st_rates.max()),standing_recall=float(st_rates.mean()),
                observed_errors=float(errors.mean()),shuffle_errors=diag.get("shuffle_errors"),
                shuffle_standing=diag.get("shuffle_standing"),observed_minus_shuffled=diag.get("observed_minus_shuffled")))
    t.write_rows(out/"sensitivity.csv",rows)
    t.write_json(out/"audit.json",dict(status="PASS",engine=t.REV,test_used=False,receipts=[t.checksum(
        folder/"verification.json") for folder in (p,repeat)],script=t.checksum(Path(__file__)),
        shuffle_seed=20261227,repetitions=1000,results=t.checksum(out/"sensitivity.csv")))


if __name__=="__main__":
    p,repeat=map(Path,sys.argv[1:3])
    if len(sys.argv)>3:
        audit(p,repeat,Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=p/("audit_"+repeat.name)
        out.mkdir()
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(p),str(repeat),str(out)],t.HERE,timeout=600)
        t.require((out/"audit.json").exists(),"Audit failed")
        print("PASS",out)
