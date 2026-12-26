"""Replay check, negative controls and track-weighted evaluation. No retraining."""
import sys
from pathlib import Path
import numpy as np
from semantic_three_way import decide,ARMS
from semantic_three_report import measure
from continuous_safer import t


def verified(p):
    proof=t.read(p/"verification.json")
    t.require(proof["engine"]==t.REV and not proof["test_used"] and proof["status"]=="PASS","Invalid provenance")
    for k,v in proof["files"].items():
        t.checked(p/k,v)
    return proof


def audit(root,other,out):
    proof=verified(root)
    t.require(root.resolve()!=other.resolve() and verified(other)==proof,"Not an exact repeat")
    a=dict(np.load(root/"predictions.npz"))
    y=a["y"]
    pred=a["pred"]
    coef=t.read(root/"model.json")["coef"]
    def reapply(r):
        return decide(pred[0],a["post"],a["cam"],r,coef)[2]
    gated=a["radar"]*a["gate"]
    t.require(np.array_equal(reapply(gated),pred[6]) and np.array_equal(reapply(gated*0),a["no10"]),"Replay")
    controls=dict(M10=pred[6],no_lidar=a["no10"],unit_gate=reapply(a["radar"]))
    rng=np.random.default_rng(20261227)
    rows=[]
    tracks=[]
    for name,mask in (("Lobby",a["split"]=="validation"),("Floors",a["split"]=="floor_reviewed")):
        keys=sorted(set(zip(a["scene"][mask],a["track_id"][mask])))
        for i,arm in enumerate(ARMS):
            errors=[]
            stands=[]
            for scene,track in keys:
                ix=mask&(y==1)&(a["scene"]==scene)&(a["track_id"]==track)
                if ix.any():
                    errors.append(np.mean(pred[i][:,ix]==2))
                    stands.append(np.mean(pred[i][:,ix]==1))
            tracks.append(dict(subset=name,arm=arm,tracks=len(errors),stand_sit=np.mean(errors),stand_recall=np.mean(stands)))
        eligible=mask&a["present"]&(pred[0,0]>=0)
        def shuffled():
            idx=[np.flatnonzero(eligible&(a["scene"]==scene)) for scene in np.unique(a["scene"][mask])]
            for _ in range(1000):
                r=a["radar"].copy()
                for ids in idx:
                    r[ids]=rng.permutation(r[ids])
                yield reapply(r*a["gate"])
        for label,arr in [*((k,[v]) for k,v in controls.items()),("shuffled",shuffled())]:
            results=[]
            for mat in arr:
                for j,row in enumerate(mat):
                    results.append(measure(y[mask],row[mask],pred[0,j,mask])[0])
            rows.append(dict(subset=name,mode=label,**{k:float(np.mean([r[k] for r in results]))
                for k in ("stand_sit","sit_stand","stand_recall","walk_recall","stand_walk","walk_stand",
                          "swaps","macro_f1","correct_share")}))
    t.write_rows(out/"controls.csv",rows)
    t.write_rows(out/"track_rates.csv",tracks)
    t.write_json(out/"audit.json",dict(status="PASS",test_used=False,engine=t.REV,
        verified=[t.checksum(p/"verification.json") for p in (root,other)],repeats=1000,seed=20261227,
        code=t.checksum(Path(__file__)),files={f.name:t.checksum(f) for f in out.iterdir()}))


if __name__=="__main__":
    root,other=map(Path,sys.argv[1:3])
    if len(sys.argv)==4:
        audit(root,other,Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=root/("audit_"+other.name)
        out.mkdir()
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root),str(other),str(out)],t.HERE,timeout=600)
        t.require((out/"audit.json").exists(),"Audit failed")
        print("PASS",out)
